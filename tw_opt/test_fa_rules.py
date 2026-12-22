"""The FA problem of kernels.py against three independent statements of the same rules.
  a) the compile-time check of fa_prefill_v5 (check_sched, re-written here from the kernel text): same set of orders / delays / slots;
  b) a replay of buffer contents (who wrote the slot that is read), which knows nothing about dependences or distances;
  c) the plans the solver gave before the q_raw rule existed: they are rejected, and the replay shows the overwritten Q.
usage: python -m tw_opt.test_fa_rules OUT.json [dir with the old per-shape.json]"""
import itertools
import json
import random
import sys
from pathlib import Path
import numpy as np
from . import joint as J, kernels as K

LET = "FKSVXPO"
HEAD = {c: K.IX[xs[0]] for c, xs in K.FA_CHAIN.items()}


def check_sched(order, lag, ns, nb):
    """fa_prefill_v5.check_sched: order = letters in main-thread order, lag / ns = dicts."""
    pos = {c: i for i, c in enumerate(order)}
    gap = lambda a, x, d: lag[x] - lag[a] + d - (1 if pos[a] > pos[x] else 0)
    if order[0] != "F" or lag["F"]:
        return False
    if min(gap("F", "K", 0), gap("K", "S", 0), gap("F", "V", 0), gap("S", "X", 0), gap("X", "P", 0), gap("V", "P", 0), gap("P", "O", 0)) < 0:
        return False
    if min(gap("P", "X", 1), gap("O", "P", nb), gap("X", "K", nb + 1)) < 0:
        return False
    return min(gap("K", "F", ns[0]), gap("V", "F", ns[1]), gap("S", "K", ns[2]), gap("P", "V", ns[3]), gap("X", "S", ns[4]), gap("P", "X", ns[5]), gap("X", "F", 4)) >= 0


def replay(order, lag, ns, nb, KVH, q_fetch="after layout"):
    """Every item in main-thread order on tagged buffers (asynchronous work = at its submit or, the other extreme, at its wait: here the
    content is judged when the main thread passes the reader, which is what a wait in front of the reader guarantees).
    q_fetch = 'with V': the old placement, Q of head h+1 queued with the first V fetch of head h.  -> list of wrong reads."""
    N, bad, mem = KVH * nb, [], {}

    def rd(buf, i, tag, u):
        if mem.get((buf, i)) != tag:
            bad.append((buf, u, mem.get((buf, i)), tag))
    mem["q_raw", 0] = 0
    for c in range(N + max(lag.values())):
        for x in order:
            u = c - lag[x]
            if not 0 <= u < N:
                continue
            h, b = divmod(u, nb)
            if x == "F":
                mem["k_raw", u % ns[0]] = u
                mem["v_raw", u % ns[1]] = u
                mem["mask", u % 4] = u
                if q_fetch == "with V" and b == 0 and h + 1 < KVH:
                    mem["q_raw", 0] = h + 1
            elif x == "K":
                if b == 0:
                    rd("q_raw", 0, h, u)
                    mem["q2", h % 2] = h
                    if q_fetch != "with V" and h + 1 < KVH:
                        mem["q_raw", 0] = h + 1
                rd("k_raw", u % ns[0], u, u)
                mem["k", u % ns[2]] = u
            elif x == "S":
                rd("q2", h % 2, h, u)
                rd("k", u % ns[2], u, u)
                mem["scores", u % ns[4]] = u
            elif x == "V":
                rd("v_raw", u % ns[1], u, u)
                mem["v", u % ns[3]] = u
            elif x == "X":
                rd("scores", u % ns[4], u, u)
                rd("mask", u % 4, u, u)
                rd("q2", h % 2, h, u)              # S of this unit has read it by now at the latest
                if b:
                    rd("maxsum", 0, u - 1, u)
                mem["maxsum", 0] = u
                mem["prob", u % ns[5]] = u
            elif x == "P":
                rd("prob", u % ns[5], u, u)
                rd("v", u % ns[3], u, u)
                if b:
                    rd("out", 0, u - 1, u)
                mem["out", 0] = u
                if b == nb - 1:
                    rd("maxsum", 0, u, u)
                    mem["orow", 0] = h
            elif x == "O" and b == nb - 1:
                rd("orow", 0, h, u)
    return bad


def letters(seq, lags):
    inv = {HEAD[c]: c for c in LET}
    return "".join(inv[x] for x in seq if x in inv), {c: int(lags[HEAD[c]]) for c in LET}


def main():
    out = dict(space=[], old_plans=[])
    s = dict(S=512, H=32, KVH=8)
    box = dict(F=[0], K=range(3), S=range(5), V=range(3), X=range(5), P=range(5), O=range(5))
    for nb in (1, 2, 3, 4, 5, 8):
        S_ = dict(S=64 * nb, H=32, KVH=8)
        p, = K.fa_problem(S_, [dict(BR=64, BC=64, store=1, kn=1)], 8 << 20, (), 2)
        S, G, Nd = J.schedules(p)
        mine = {letters(a, g)[0] + "".join(str(letters(a, g)[1][c]) for c in LET): tuple(map(int, n)) for a, g, n in zip(S, G, Nd)}
        theirs, checks = {}, 0
        for rest in itertools.permutations("KSVXPO"):
            order = "F" + "".join(rest)
            for l in itertools.product(*(box[c] for c in LET)):
                lag = dict(zip(LET, l))
                checks += 1
                if check_sched(order, lag, (2,) * 6, nb):
                    need = tuple(1 if check_sched(order, lag, tuple(1 if b == k else 2 for k in range(6)), nb) else 2 for b in range(6))
                    theirs[order + "".join(map(str, l))] = need
        R = random.Random(nb)
        keys, wrong, missed, tried = sorted(theirs), 0, 0, 0
        for k in R.sample(keys, min(1500, len(keys))):
            lag = dict(zip(LET, map(int, k[7:])))
            wrong += bool(replay(k[:7], lag, theirs[k], nb, 5))
            for b in range(6):                   # one slot less than needed: must be a wrong read
                if theirs[k][b] == 2:
                    tried += 1
                    missed += not replay(k[:7], lag, tuple(1 if j == b else theirs[k][j] for j in range(6)), nb, 5)
        out["space"].append(dict(blocks_per_head=nb, candidates_checked=checks, legal_by_solver=len(mine), legal_by_kernel_check=len(theirs), identical_with_slot_needs=mine == theirs,
                                 replayed=min(1500, len(keys)), wrong_reads_in_legal=wrong, one_slot_less_tried=tried, one_slot_less_not_detected=missed))
        print(out["space"][-1])
    # the old placement inside the new model: Fq next to Fv; empty with one q_raw slot, not empty with two
    for q in (1, 2):
        p, = K.fa_problem(s, [dict(BR=64, BC=128, store=1, kn=1)], 8 << 20, (), 2)
        ix = K.IX
        p.deps = K.fa_deps(4, q)
        p.pins = [(ix[a], ix[b]) for a, b in (("Fq0", "Fk"), ("Fk", "Fv"), ("Fv", "Fq"), ("Kq", "K"), ("P", "N"), ("O", "W"))]
        p.lag_box = [[0] if x in ("Fq0", "Fk", "Fv", "Fq") else b for x, b in zip(K.FA_ITEMS, p.lag_box)]
        p.__post_init__()
        out[f"old_q_fetch_placement_schedules_with_{q}_q_raw_slot"] = len(J.schedules(p)[0])
    print({k: v for k, v in out.items() if k.startswith("old_q")})
    old = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    for f in ("per-shape.json", "per-shape-t7.json") if old else ():
        for r in json.loads((old / f).read_text()):
            if r["op"] != "fa" or not r["joint"]:
                continue
            j, t, sh = r["joint"], r["joint"]["tile"], r["shape"]
            order = "".join({"Fk": "F"}.get(x, x) for x in j["order"] if x in ("Fk", "K", "S", "V", "X", "P", "O"))
            lag = {c: j["lag"]["Fk" if c == "F" else c] for c in LET}
            ns = [j["slots"][b] for b in K.FA_BUFS]
            nb = K.cd(sh["S"], t["BC"])
            # as given: Fq where the old model had it (right behind Fv)
            full = []
            for c in order:
                full += {"F": ["Fq0", "Fk", "Fv", "Fq"], "K": ["Kq", "K"]}.get(c, K.FA_CHAIN[c])
            pos = {x: i for i, x in enumerate(full)}
            L = {x: lag[c] for c, xs in K.FA_CHAIN.items() for x in xs}
            L["Fq"] = 0
            viol = [f"{K.FA_ITEMS[a]}->{K.FA_ITEMS[b]} d={d}" for a, b, d, o in K.fa_deps(nb)
                    if L[K.FA_ITEMS[b]] - L[K.FA_ITEMS[a]] + d < (0 if pos[K.FA_ITEMS[a]] < pos[K.FA_ITEMS[b]] else 1)]
            bad = replay(order, lag, ns, nb, sh["KVH"], "with V")
            out["old_plans"].append(dict(set=f, key=r["key"], mib=r["capacity_mib"], tile=list(t.values()), order=order, lag=lag, slots=ns, violated_rules=viol,
                                         wrong_reads_replayed=len(bad), kinds=sorted({b[0] for b in bad}), same_order_legal_with_q_fetch_after_layout=check_sched(order, lag, ns, nb)))
    if old:
        o = out["old_plans"]
        out["old_plans_summary"] = dict(plans=len(o), rejected_by_new_model=sum(bool(x["violated_rules"]) for x in o), rejected_by_q_raw_rule=sum("Kq->Fq d=0" in x["violated_rules"] for x in o),
                                        replay_reads_overwritten_q=sum("q_raw" in x["kinds"] for x in o), legal_once_q_fetch_moved=sum(x["same_order_legal_with_q_fetch_after_layout"] for x in o))
        print(out["old_plans_summary"])
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
