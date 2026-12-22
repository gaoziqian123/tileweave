"""Event-level models of the two kernels that have fitted coefficients, from their cost descriptions (tw_cost/descriptions).

Same work expressions and coefficients as tw_cost/pipeline.py; what changes is that waiting is simulated instead of being
max(vector, matrix, transfer) + coordination.  Consequences:
  * coordination runs on the main thread and adds to the vector blocks, not to whichever engine is longest;
  * FA's "hmx_lead" term (the wait for the first product of a block) is left out, the simulation contains that wait;
  * two transfers the description leaves out (FA's query fetch and staged output) are added at the fitted cost per KiB;
  * FA's items, dependences and single-slot buffers are those of fa_prefill_v5, including the one q_raw slot (2026-12-15).
"""
import json
from functools import lru_cache
import numpy as np
from tw_cost import pipeline as P
from . import joint as J
from .export import ROOT

T7 = ROOT / "data" / "t7"                      # coefficients and selection rows of the T7 cost-model evaluation (subset)
cd = lambda a, b: -(-a // b)
up = lambda a, m: cd(a, m) * m
W = 6


@lru_cache(None)
def desc(op):
    return P.Desc(ROOT / "tw_cost/descriptions" / {"fa": "fa_prefill_v4.json", "gemm": "gemm_prefill_packed_v2.json"}[op])


USE = {}                       # op -> coefficients used instead of the ones fitted by dev-t7-cost-solver (see calibrate.py)
FA_KEYS = {5: ("vector:softmax_v4", "vector:prepare_q_pair"), 4: ("vector:softmax_tv", "vector:prepare_q"), 3: ("vector:softmax_quad", "vector:prepare_q")}
VERSION = [5]                  # FA kernel version whose softmax / Q-layout coefficients apply (calibration points of v3 use 3 and 4)


@lru_cache(None)
def t7_coefficients(op):
    return json.loads((T7 / "evaluation.json").read_text())["coefficients_all_data_us"][op]


def coefficients(op):
    return USE.get(op) or t7_coefficients(op)


def vector(op):
    c = t7_coefficients(op)
    return np.array([c[k] for k in desc(op).keys])


# ---- FA prefill, item stream of fa_prefill_v5 (order=3; v4 = FA_NOW) ------------------------------------------------------
# Items as the kernel runs them.  Q has ONE raw slot (q_raw): the next head's Q may be fetched only after the Q layout of the
# current head has read the slot, so the Q fetch and the Q layout are items of their own (until 2026-12-15 the Q fetch was part of
# item Fv and the constraint was missing: the solver then fetched the next Q over the one not yet read).
FA_ITEMS = ["Fq0", "Fk", "Fv", "Kq", "Fq", "K", "S", "V", "X", "P", "N", "O", "W"]
FA_TEXT = dict(Fq0="fetch Q of head 0 (first unit only)", Fk="fetch K", Fv="fetch V and the mask, queued right behind K", Kq="Q layout of a new head (reads q_raw)",
               Fq="fetch Q of the next head into q_raw (its only slot)", K="K layout", S="submit Q*K^T", V="V layout", X="softmax", P="submit P*V",
               N="build the inverse diagonal and submit the normalisation (last unit of a head)", O="store of a finished head", W="its transfer")
FA_ENGINE = [2, 2, 2, 0, 2, 0, 1, 0, 0, 1, 1, 0, 2]
FA_BUFS = ["k_raw", "v_raw", "k", "v", "scores", "prob"]
FA_PINS = [("Fq0", "Fk"), ("Fk", "Fv"), ("Kq", "Fq"), ("Fq", "K"), ("P", "N"), ("O", "W")]       # what fa_prefill_v5 keeps together
FA_Q_RAW_SLOTS = 1
IX = {n: i for i, n in enumerate(FA_ITEMS)}
FA_CHAIN = dict(F=["Fq0", "Fk", "Fv"], K=["Kq", "Fq", "K"], S=["S"], V=["V"], X=["X"], P=["P", "N"], O=["O", "W"])                # the kernel's seven items


def fa_order(order, delays, slots):
    """Schedule in this model's terms: order = the kernel's items by letter (F K S V X P O), delays per letter, slots of FA_BUFS."""
    seq = [IX[x] for c in order for x in FA_CHAIN[c]]
    lags = [0] * len(FA_ITEMS)
    for c, d in zip(order, delays):
        for x in FA_CHAIN[c]:
            lags[IX[x]] = d
    return dict(seq=seq, lags=lags, slots=list(slots))


FA_NOW = fa_order("VPKSXOF", [2, 3, 1, 1, 2, 3, 0], [2] * 6)          # v4: see also the extra wait, LEGACY below
LEGACY = [False]                                                     # True: v4 waits for P*V of the previous unit before the next fetch


def fa_inverse_copies(S, BR):
    """How many of the two 128-byte loads of one 64-row step of the inverse stay calls of memcpy on on-chip memory in the compiled kernel (tool chain 21.0.04).
    One query block: the row count is a constant, none.  Otherwise the compiler has to bound min(BR, S - q) from below; it can when S - q needs no borrow:
    S = 2^k, or S = 2^k - 2^j with BR a multiple of 2^j.  Then one call is left, otherwise two."""
    if BR >= S:
        return 0
    low = S & -S
    return 1 if S == low or ((S + low) & S == 0 and BR % low == 0) else 2


def fa_phase(s, t, q, switches=()):
    """(dur, sub) of the unit stream of one q block with q query rows.  switches: what-if changes, see candidates.py.
    Coefficients that older fits do not have (per submit, per wait, per job ...) count as 0."""
    c, G, D, BC = coefficients("fa"), s["H"] // s["KVH"], 128, t["BC"]
    nb = cd(s["S"], BC)
    knx = t["kn"] == 1 and s["S"] % BC == 0
    r, R = G * q, up(G * q, 32) // 32
    N, n = s["KVH"] * nb, len(FA_ITEMS)
    dur, sub = np.full((n, N), -1.0), np.zeros((n, N))
    free = "no_coordination" in switches
    z = lambda k: 0.0 if free else c.get("coordinator:" + k, 0.0)
    disp, hs, ds, hw, dw = z("dispatch_stream"), z("hmx_submit"), z("dma_submit"), z("hmx_wait"), z("dma_wait")
    job, xfer = c.get("matrix:job", 0.0), c.get("transfer:job", 0.0)
    tile, out_ = c["matrix:hmx_tile"], c["matrix:hmx_out"]
    # Terms measured per mechanism; a set without them gives the old sums.  A diagonal x matrix tile in front of a reduction and one that stands alone cost
    # more than a tile of a reduction; the first product of a head has none.  The inverse costs its vector work plus the copies that stay calls.
    pre, norm = (c[k] if k in c else tile for k in ("matrix:prefix", "matrix:norm"))
    inv_row = z("inverse_row_known") + fa_inverse_copies(s["S"], t["BR"]) * z("inverse_copy") if "coordinator:inverse_copy" in c else z("inverse_row")
    kib = c["transfer:dma_kib"] / 1024
    Fq0, Fk, Fv, Kq, Fq, K, S, V, X, Pv, Nm, O, Wr = range(n)
    heads = sorted({0, min(1, s["KVH"] - 1), s["KVH"] - 1})
    for u in (h * nb + b for h in heads for b in range(nb)):
        h, b = divmod(u, nb)
        kv = min(BC, s["S"] - b * BC)
        k32 = cd(kv, 32)
        first, last = b == 0, b == nb - 1
        if u == 0:
            dur[Fq0, u], sub[Fq0, u] = r * D * 2 * kib + xfer, ds
        dur[Fk, u], sub[Fk, u] = kv * D * 2 * kib + xfer, ds + z("unit")
        mask = nb > 4 or h == 0
        dur[Fv, u], sub[Fv, u] = (kv * D * 2 + (q * kv * 2 if mask else 0)) * kib + xfer * (1 + mask), ds * (1 + mask)
        if first:
            dur[Kq, u] = cd(cd(r, 2), W) * c[FA_KEYS[VERSION[0]][1]] + disp + dw
            if h + 1 < s["KVH"]:
                dur[Fq, u], sub[Fq, u] = r * D * 2 * kib + xfer, ds
        dur[K, u] = (cd(BC // 32, W) * c["vector:prepare_k_col"] if knx else cd(k32 * 4, W) * c["vector:prepare_k_tile"]) + disp + dw + hw
        dur[S, u], sub[S, u] = R * k32 * 4 * tile + R * k32 * out_ + job, hs
        dur[V, u] = cd(k32 * 16, W) * c["vector:prepare_v"] + disp + dw + hw
        if "merge_v_x" in switches:
            dur[V, u] -= disp
        dur[X, u] = cd(cd(r, 64), W) * (c["vector:softmax_row"] + cd(kv, 64) * c[FA_KEYS[VERSION[0]][0]]) + disp + dw + 2 * hw + (r * z("fill_row") if first else 0)
        dur[Pv, u], sub[Pv, u] = R * k32 * 4 * tile + (0.0 if first and "matrix:prefix" in c else R * 4 * pre) + R * 4 * out_ + job, hs
        if last:
            inv = r * inv_row
            if "inverse_on_workers" in switches:
                inv = cd(cd(r, 64), W) * 64 * inv_row + disp
            dur[Nm, u], sub[Nm, u] = R * 4 * norm + job, inv + hs
            op = "vector:store_vtcm" if t["store"] else "vector:store_ddr"
            dur[O, u] = cd(q, W) * G * c[op] + disp + hw
            if t["store"]:
                dur[Wr, u], sub[Wr, u] = r * D * 4 * kib + xfer, ds
    for h in range(2, s["KVH"] - 1):
        dur[:, h * nb:(h + 1) * nb], sub[:, h * nb:(h + 1) * nb] = dur[:, nb:2 * nb], sub[:, nb:2 * nb]
    return dur, sub


def fa_bytes(s, t):
    """(bytes per slot of the ring buffers, everything else incl. alignment slack and pool)."""
    d = desc("fa")
    sc = d.scope(s, t)
    size = {n: int(eval(b, P.EXACT, sc)) for n, b, w in d.buffers if eval(w, P.EXACT, sc)}
    k = "knb" if sc["knx"] else "k"
    slot = [size["k_raw"] // 2, size["v_raw"] // 2, size[k] // 2, size["v"] // 2, size["scores"] // 2, (size["probabilities"] + size["diagonal"]) // 2]
    if not sc["knx"]:
        slot[2] += size["knb"] // 2                     # the unused K^T buffer follows the k slot count too
    else:
        slot[2] += size["k"] // 2                       # kn=1 allocates both K layouts with the k slot count
    return slot, d.onchip(s, t) - 2 * sum(slot)


def fa_option(s, t, switches=()):
    full, tail = divmod(s["S"], t["BR"])
    c = coefficients("fa")
    ph = [(full, *fa_phase(s, t, t["BR"], switches))] if full else []
    ph += [(1, *fa_phase(s, t, tail, switches))] if tail else []
    G = s["H"] // s["KVH"]
    fill = (up(G * tail, 32) * 2 * (2 * 128 + 2 * t["BC"]) + 4 * cd(up(G * tail, 32), G) * t["BC"] * 2) / 1024 if tail else 0     # KiB cleared before a tail q block
    off = c["coordinator:call"] + (0 if "no_coordination" in switches else (full + bool(tail)) * c.get("coordinator:qblock", c["coordinator:dispatch_stream"])
                                   + fill * c.get("coordinator:tail_kib", 0.0))
    slot, fixed = fa_bytes(s, t)
    return J.Option(tuple(t.values()), ph, slot, fixed, off)


def fa_deps(nb, q_raw_slots=FA_Q_RAW_SLOTS):
    """(producer, consumer, distance in units, order only)."""
    Fq0, Fk, Fv, Kq, Fq, K, S, V, X, Pv, N, O, Wr = range(len(FA_ITEMS))
    deps = [(Fq0, Kq, 0, 0), (Fq, Kq, nb, 0), (Fk, K, 0, 0), (Fv, V, 0, 0), (Kq, S, 0, 0), (K, S, 0, 0), (S, X, 0, 0), (Fv, X, 0, 0), (X, Pv, 0, 0), (V, Pv, 0, 0),
            (Pv, N, 0, 0), (N, O, 0, 0), (O, Wr, 0, 0),
            (Kq, Fq, (q_raw_slots - 1) * nb, 0),                          # q_raw: Q of head h+1 may be written once head h+1-slots has been read
            (X, X, 1, 0), (Pv, Pv, 1, 0), (N, X, 1, 1),                   # maxima / sums and the output accumulator are kept in place
            (S, Kq, nb + 1, 0), (X, Kq, nb + 1, 1),                       # two Q tile planes
            (O, N, nb, 0), (Wr, O, 2 * nb, 0),                            # one inverse / output_row, two output staging slots
            (X, Fk, 4, 1)]                                                # four mask slots
    if LEGACY[0]:
        deps.append((Pv, Fk, 3, 0))
    return deps


def fa_problem(s, tiles, capacity, switches=(), smax=3):
    """Problems grouped by the number of blocks per head (some dependences reach one or two heads back)."""
    groups = {}
    for t in tiles:
        groups.setdefault(cd(s["S"], t["BC"]), []).append(t)
    out = []
    Fq0, Fk, Fv, Kq, Fq, K, S, V, X, Pv, N, O, Wr = range(len(FA_ITEMS))
    for nb, ts in sorted(groups.items()):
        bufs = [("k_raw", Fk, [K, Fk], smax), ("v_raw", Fv, [V, Fv], smax), ("k", K, [S, K], smax), ("v", V, [Pv, V], smax), ("scores", S, [X, S], smax),
                ("prob", X, [Pv, X], smax)]
        one = dict(F=[0], K=range(0, 3), S=range(0, 5), V=range(0, 3), X=range(0, 5), P=range(0, 5), O=range(0, 5))
        box = [next(one[c] for c, xs in FA_CHAIN.items() if x in xs) for x in FA_ITEMS]
        out.append(J.Problem(FA_ITEMS, FA_ENGINE, fa_deps(nb), bufs, [fa_option(s, t, switches) for t in ts], capacity, lag_box=box, pins=[(IX[a], IX[b]) for a, b in FA_PINS]))
    return out


# ---- GEMM prefill, packed weight, v2 ------------------------------------------------------------------------------------
GEMM_ITEMS = ["D", "A", "M", "O", "W"]
GEMM_TEXT = dict(D="fetch a weight block", A="pack the activation (once per pass)", M="submit the product", O="convert / store the output", W="its transfer")
GEMM_ENGINE = [2, 0, 1, 0, 2]
GEMM_BUFS = ["B", "C", "Ys"]
GEMM_NOW = dict(seq=[1, 2, 0, 3, 4], lags=[0, 0, 2, 3, 3], slots=[3, 2, 2])


def gemm_phase(s, t, m, switches=()):
    c, N, K = coefficients("gemm"), s["N"], s["K"]
    n_ = cd(N, t["BC"])
    dur, sub = np.full((5, n_), -1.0), np.zeros((5, n_))
    # With coefficients measured per mechanism the fork-join, the submits, the waits and the start of a job are separate terms, on the
    # engine that pays them; with the older sets coordinator:dispatch stands for all of them (then every term below is 0).
    free = "no_coordination" in switches
    z = lambda k, d=0.0: 0.0 if free else c.get("coordinator:" + k, d)
    disp = z("fork_join", c["coordinator:dispatch"])
    hs, hw, ds, dw = z("hmx_submit"), z("hmx_wait"), z("dma_submit"), z("dma_wait")
    job, xfer = c.get("matrix:job", 0.0), c.get("transfer:job", 0.0)
    for j in range(n_):
        n = min(t["BC"], N - j * t["BC"])
        dur[0, j], sub[0, j] = n * K * 2 / 1024 * c["transfer:dma_kib"] + xfer, ds
        if j == 0:
            a = t["act_slots"]                           # bound by its own transfers: fill the chain once, then per KiB (and per row pair with one slot)
            dur[1, j] = disp + z("pass") + (c[f"pack:fill{a}"] + up(m, 32) * K / 512 * c[f"pack:kib{a}"] + (cd(m, 32) * 16 * c["pack:pair1"] if a == 1 else 0.0) if f"pack:fill{a}" in c
                                else cd(cd(m, 32) * 16, W) * K / 1024 * c[f"vector:pack_act{a}"])
        dur[2, j], sub[2, j] = cd(m, 32) * cd(n, 32) * ((K // 32) * c["matrix:hmx_tile"] + c["matrix:hmx_out"]) + job, dw + hs
        if not t["out_stage"] and "vector:unpack_ddr_kib" in c:      # bound by the write-back to DDR, the same for a row shorter than the write grain
            conv = m * max(n * 4 / 1024, c.get("transfer:grain_kib", 0.0)) * c["vector:unpack_ddr_kib"]
        else:
            conv = cd(m // 2, W) * n / 32 * c["vector:unpack_vtcm" if t["out_stage"] else "vector:unpack_ddr"]
        dur[3, j] = conv + disp + hw + (dw if t["out_stage"] else 0.0)
        if t["out_stage"]:
            # a row shorter than the write grain takes the time of a whole grain
            dur[4, j] = m * max(n * 4 / 1024, c.get("transfer:grain_kib", 0.0)) * c.get("transfer:out_kib", c["transfer:dma_kib"]) + m * c.get("transfer:out_row", c["transfer:dma_row"]) + xfer
            sub[4, j] = ds + m * z("flush_row") + m * n * 4 / 1024 * z("flush_kib")
    return dur, sub


def gemm_bytes(s, t):
    b, c = t["BC"] * s["K"] * 2, t["BR"] * t["BC"] * 2
    slot = [b, c, 2 * c if t["out_stage"] else 0]
    return slot, desc("gemm").onchip(s, t) - 3 * slot[0] - 2 * slot[1] - 2 * slot[2]


def gemm_option(s, t, switches=()):
    full, tail = divmod(s["M"], t["BR"])
    ph = [(full, *gemm_phase(s, t, t["BR"], switches))] if full else []
    ph += [(1, *gemm_phase(s, t, tail, switches))] if tail else []
    slot, fixed = gemm_bytes(s, t)
    return J.Option(tuple(t.values()), ph, slot, fixed, coefficients("gemm")["coordinator:call"])


def gemm_problem(s, tiles, capacity, switches=(), smax=3):
    Df, A, M, O, Wr = range(5)
    deps = [(Df, M, 0, 0), (A, M, 0, 0), (M, O, 0, 0), (O, Wr, 0, 0)]
    bufs = [("B", Df, [M, Df], smax), ("C", M, [O, M], smax), ("Ys", O, [Wr, O], smax)]
    box = [[3], range(0, 6), range(3, 7), range(3, 8), range(3, 8)]
    return [J.Problem(GEMM_ITEMS, GEMM_ENGINE, deps, bufs, [gemm_option(s, t, switches) for t in tiles], capacity, lag_box=box, pins=[(O, Wr)])]


OPS = dict(fa=dict(problem=fa_problem, now=FA_NOW, names=["BR", "BC", "store", "kn"], items=FA_ITEMS, bufs=FA_BUFS),
           gemm=dict(problem=gemm_problem, now=GEMM_NOW, names=["BR", "BC", "out_stage", "act_slots"], items=GEMM_ITEMS, bufs=GEMM_BUFS))


def shapes(op):
    """[(key, shape, block sizes in use, measured us, rule default)]."""
    e = json.loads((T7 / "evaluation.json").read_text())["selection"]["fa_v4" if op == "fa" else "gemm"]["full_space"]
    inv = json.loads((T7 / "data-inventory.json").read_text())
    sh = {r["key"]: r["shape"] for d in inv.values() for r in d["rows"] if r["op"].startswith(op)}
    n = OPS[op]["names"]
    return [(k, sh[k], dict(zip(n, x["current"]["tile"])), x["current"]["measured_us"],
             dict(zip(n, x["rule_default"]["tile"])) if x.get("rule_default") else None) for k, x in e.items()]


def legal_tiles(op, s, limit):
    """Every block size the kernel accepts; capacity is left to the solver."""
    import itertools
    d = desc(op)
    dom = d.domain(s)
    out = []
    for v in itertools.product(*dom.values()):
        t = dict(zip(dom, v))
        sc = d.scope(s, t)
        if all(eval(e, P.EXACT, sc) for e, _ in d.constraints):
            out.append(t)
    return out


def evaluate(op, s, t, order=None, switches=()):
    """Model time of block sizes t under a given schedule (default: the one in the kernel)."""
    o = order or OPS[op]["now"]
    p, = OPS[op]["problem"](s, [t], 8 << 20, switches)
    x = p.options[0]
    return x.offset + sum(c * J.simulate(p, d, q, o["seq"], o["lags"], o["slots"]) for c, d, q in x.phases)
