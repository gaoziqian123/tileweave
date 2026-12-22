"""Mamba2 SSD prefill (v2 algorithm, chunk 64) as a lag-pipeline serial program (batch C of sched-allops, 2026-12-21).  Solver: steps/lag.py.

Serial meaning (one resident batch of heads; all core shapes keep every head resident):
    for window of chunks:                                                   # window blocks, once per window
        1 prep_group   B, C rows of each (chunk, group) -> C tiles, B^T tiles     (DMA + row_tile16 / row_half / tr_kn: derived)
        2 prep_scalars dt -> dt_s = softplus(dt + bias), cum = cumsum(dt_s A)      (DMA + m_prep / tr_rr32: derived)
        3 cb           CB = C B^T per (chunk, group)                              (matrix)
        4 unpack       CB tiles -> float32                                        (gp_stage: derived)
        for item i = (chunk w, head group k):                               # item blocks
            5 A        fetch x;  M tiles (L recurrence m_rec: hand), x tiles (m_x: derived), S^T tiles (row_tile16: derived);
                       chunk 0: fetch S0 and transpose it into the state (tr_rr32: derived)
            6 H        y_diag = M x, y_off = C S^T, dS = B^T X~                   (matrix, all heads of the item)
            7 B        y = y_diag + e^cum y_off (m_y: derived), store y;  S = S e^cum_end + dS (m_s: derived);
                       last chunk: transpose the state and store S1 (tr_rr32: derived)
The carried value is the state of a head ("head" buffer): item i + P (the same heads, next chunk) reads what item i wrote.
Block code: the batch-2 derived kernel (dev-derive-allops2-20261221/mamba2/kernel/kernel.py: v2 + derived blocks, sources there);
kernel() below rewrites only the outer schedule of that text (job_pipe, the step loop, the slot / per-head buffer sizes) from a plan.
"""
import json
import math
import re
from pathlib import Path

ORDER = ["A", "H", "B"]
ENGINE = {"A": "vector", "H": "matrix", "B": "vector"}
READS = {"A": ["cb32", "cumT", "dtsT", "state@prev"], "H": ["mt", "xct", "sct", "xwct", "ct", "btt"], "B": ["ydt", "yot", "dst", "cumT", "state@prev"]}
WRITES = {"A": ["mt", "xct", "xwct", "sct"], "H": ["ydt", "yot", "dst"], "B": ["state"]}
BUFFERS = {"mt": "slot", "xct": "slot", "xwct": "slot", "sct": "slot", "ydt": "slot", "yot": "slot", "dst": "slot", "state": "head",
           "cb32": "window", "cumT": "window", "dtsT": "window", "ct": "window", "btt": "window"}
SOURCES = {"A": "phase_a (v2 kernel.py:262-307 + derived m_x, row_tile16, tr_rr32; m_rec hand)", "H": "job_h (v2 kernel.py:395-401, hmx_product)",
           "B": "phase_b (v2 kernel.py:310-366 + derived m_y, m_s, tr_rr32)", "window": "job_prep / job_cb / job_unpack (v2 + derived row_tile16, row_half, tr_kn, m_prep, tr_rr32, gp_stage)"}
WORKERS = 6
CAPACITY = 8 * 1024 * 1024 - 256 * 1024          # record bytes, the v2 planner budget (mamba2_prefill_v2/test_kernel.py VTCM_BYTES - VTCM_RESERVE)
WORKSPACE_EXTRA = 61410                          # compiler workspace = record + this (all 22 batch-2 artifacts)

# core shapes (docs/results-core-zh.md section 3) and the windows of the core artifacts (generation-parameters.json of batch 2 = v2 planner)
SHAPES = [dict(T=t, H=h, G=g) for t, h, g in ((64, 48, 1), (192, 48, 1), (256, 32, 1), (256, 64, 1), (256, 80, 1), (256, 112, 8), (512, 32, 1), (512, 64, 1),
          (512, 80, 1), (960, 48, 1), (1024, 32, 1), (1024, 48, 1), (1024, 64, 1), (1024, 80, 1), (2048, 32, 1), (2048, 48, 1), (2048, 64, 1), (2048, 80, 1),
          (4096, 32, 1), (4096, 48, 1), (4096, 64, 1), (4096, 80, 1))]
CORE_WINDOW = {"T64_H48_G1": 1, "T192_H48_G1": 3, "T256_H32_G1": 4, "T256_H64_G1": 4, "T256_H80_G1": 4, "T256_H112_G8": 2, "T512_H32_G1": 8, "T512_H64_G1": 8,
               "T512_H80_G1": 8, "T960_H48_G1": 15, "T1024_H32_G1": 16, "T1024_H48_G1": 16, "T1024_H64_G1": 16, "T1024_H80_G1": 16, "T2048_H32_G1": 32,
               "T2048_H48_G1": 32, "T2048_H64_G1": 32, "T2048_H80_G1": 22, "T4096_H32_G1": 50, "T4096_H48_G1": 37, "T4096_H64_G1": 32, "T4096_H80_G1": 22}
TAG = lambda s: f"T{s['T']}_H{s['H']}_G{s['G']}"
HEADS = lambda s: s["H"]
RESIDENT = lambda s: s["H"]
CHUNKS = lambda s: s["T"] // 64


def hpad(s):
    h = s["H"]
    return 32 if h <= 32 else 64 if h <= 64 else 96 if h <= 96 else 128


def record(s, slots, hpw, window):
    """record bytes of the kernel (exact for the batch-2 artifacts with slots 3, hpw 1; ecdv 64 lanes since dev-ssd-kda-20261222)"""
    J, SJ, hp, G, R = WORKERS, WORKERS * hpw, hpad(s), s["G"], RESIDENT(s)
    n = 2 * hp * 4 + 2 * window * hp * 64 * 4 + window * G * (64 * 128 + 128 * 64 + 128 * 64 + 64 * 64) * 2 + window * G * 64 * 64 * 4 + R * 128 * 64 * 4
    n += slots * SJ * (3 * 64 * 64 + 128 * 64) * 2 + slots * SJ * (2 * 64 * 64 + 128 * 64) * 2
    n += SJ * 64 * 128 * 4 * 2 + J * 64 * 128 * 2 + 2 * J * 64 * hp * 4 + 2 * SJ * 64 * 64 * 4 + 2 * J * 64 * 64 * 4 + J * 128 * 64 * 4 + 1024 * 2
    n += J * 64 * 4 * 2 + J * 64 * 4              # wsv, ecv, ecdv (ecdv one full vector: the R36 twin of m_s loads d[0:64]; dev-ssd-kda-20261222)
    return n


def max_window(s, slots, hpw):
    w = 0
    while w < CHUNKS(s) and record(s, slots, hpw, w + 1) <= CAPACITY:
        w += 1
    return w


ONCHIP = lambda s, p: record(s, p["slots"], p["hpw"], p["window"])


def P(s, plan):
    """items per chunk with 6 workers (more with fewer workers: legality is checked for P and above)"""
    return math.ceil(RESIDENT(s) / (min(WORKERS, RESIDENT(s)) * plan["hpw"]))


# ---- prices (µs).  A, B, window_fixed, fixed: fitted to the 22 measured v2 times of the core table (mean |error| 3.1 %, max 9.9 %); step: the
# profile's gap between two jobs of a worker (tag 16, 254.41 µs / 122 steps) (scripts/fit_mamba2.py of
# dev-sched-allops-c-20261221; the A : B ratio from the T960 phase profile of dev-mamba2-v2-20261210 s3/p-C1-960).  H: tile counts x calib-H
# (40 tile products + 16 output tiles per head).  prep / cb / unpack per item: the same profile (tags 35, 37), estimates.
PRICES = {"A": 2.761, "B": 3.187, "H": 40 * 0.00249 + 16 * 0.00036, "matrix_job": 0.34, "matrix_wait": 0.2, "step": 2.085,
          "prep_item": 8.7, "unpack_item": 0.35, "cb_item": 16 * 0.00249 + 4 * 0.00036, "window_fixed": 42.11, "fixed": 45.288}
PRICE_NOTE = "fitted to the core v2 times (model, not measured per block); derived-block prices were not measured on a phone"


def WINDOW_US(s, plan, nwc, p):
    """prep (nwc * (groups + 1) items over the workers), CB on the matrix engine, unpack (nwc * groups items)"""
    W = WORKERS
    return (p["window_fixed"] + math.ceil(nwc * (s["G"] + 1) / W) * p["prep_item"] + p["matrix_job"] + nwc * s["G"] * p["cb_item"]
            + math.ceil(nwc * s["G"] / W) * p["unpack_item"])


def CORE(s):
    """the v2 schedule (kernel.py:520-560): run i = B(i - 2) and A(i), H(i - 1) on the matrix thread beside it; SLOTS 3; one head per worker"""
    return dict(off={"A": 0, "H": 1, "B": 2}, after={"H": False}, order=["B", "A"], slots=3, hpw=1, window=CORE_WINDOW[TAG(s)])


# dev-allops-fix2 (2026-12-22) restricted the solve to hpw 1 / slots 3 (CALIBRATED) after the hpw 2/3, slots 2 picks measured 0.82x of the core on the
# v79 phone.  dev-ssd-kda-20261222 measured the cause on the phone: three derived blocks (m_x, m_y, m_s) read their row operand from VTCM with scalar loads
# (+189 / +121 / +37 us at T960); with their register twins (arch_pick.register_twin) the UNRESTRICTED pick is 1.18x faster than the hpw 1 / slots 3
# plan of the same blocks and 1.21x faster than the core (T960).  The restriction is removed; lag.solve still honours CALIBRATED if a program sets it.


def PLANS(s):
    for oh, after in ((0, True), (1, False), (1, True), (2, False)):
        for ob in range(0, 5):
            for order in (["B", "A"], ["A", "B"]):
                for slots in (1, 2, 3, 4):
                    for hpw in (1, 2, 3):
                        w = max_window(s, slots, hpw)
                        if w < 1:
                            continue
                        yield dict(off={"A": 0, "H": oh, "B": ob}, after={"H": after}, order=order, slots=slots, hpw=hpw, window=w)


# ---- code of a plan ----
SLOT_BUFS = ["mt", "xct", "xwct", "sct", "ydt", "yot", "dst"]
HEAD_TEMPS = ["x32", "y32", "s32", "c32"]                 # DMA'd per head: one per head of a step (SJ), so a store is never overwritten in its job


def _func(text, name):
    a = text.index(f"\ndef {name}(")
    a = text.rindex("\n@H.", 0, a) + 1
    b = text.index("\n\n\n", a)
    return a, b


JOB = '''@H.worker
def job_pipe(tid, nworkers, b, x, y, s0, s1, h0, c0, hpg, groups, n_chunks,
             do_b, s_b, w_b, hb_b, nh_b, do_a, s_a, w_a, hb_a, nh_a):
    """lag plan: the vector blocks of one step, job order {ORDER}, {HPW} head(s) per worker (head j = tid + q * nworkers)"""
    H.stack_budget(STACK)
    pm(tid, 16)
    first = 0
    if c0 + w_a == 0:
        first = 1
    last = 0
    if c0 + w_b == n_chunks - 1:
        last = 1
    for q in H.serial(HPW):
        j = tid + q * nworkers
        run_a = do_a > 0 and j < nh_a
        run_b = do_b > 0 and j < nh_b
        tx = H.scalar("int64", -2)
        ts = H.scalar("int64", -2)
        tf = H.scalar("int64", -2)
        if run_a:
            h = hb_a + j
            tx = H.dma_submit(dst=b.x32[j], src=x[(c0 + w_a) * 64:(c0 + w_a) * 64 + 64, h, :])
            if FOLD == 1:
                if first == 1:
                    ts = H.dma_submit(dst=b.s32[j], src=s0[h])
{BODY}
        if FOLD == 1:
            if run_b:
                if last == 1:
                    H.wait_dma(tf)
    pm(tid, 29)'''
CALL_A = '''        if run_a:
            h = hb_a + j
            phase_a(tid, j, b, s_a, w_a, w_a * groups + h // hpg, h, h - h0, tx, first, ts)'''
CALL_B = '''        if run_b:
            h = hb_b + j
            tf = phase_b(tid, j, b, y, s1, s_b, w_b, h, h - h0, (c0 + w_b) * 64, last)'''


def _item(v, o, span):
    """lines: item index of block v in step i, its do flag, slot, chunk, first head, heads"""
    return [f"i{v} = i - {o}", f"do_{v} = 0", f"s_{v} = 0", f"w_{v} = 0", f"k_{v} = 0",
            f"if i{v} >= 0 and i{v} < n_steps:", f"    do_{v} = 1", f"    s_{v} = i{v} % SLOTS", f"    w_{v} = i{v} // nsub", f"    k_{v} = i{v} % nsub",
            f"hb_{v} = h0 + k_{v} * ipw", f"nh_{v} = H.min(ipw, nb - k_{v} * ipw)"]


def loop(plan):
    off, span = plan["off"], max(plan["off"].values()) + 1
    ind = " " * 16
    L = ["# lag plan (tileweave/tw_llm/steps/lag.py): " + json.dumps({k: plan[k] for k in ("off", "after", "order", "slots", "hpw")}, sort_keys=True),
         "ipw = H.min(nb, workers) * HPW", "nsub = (nb + ipw - 1) // ipw", "n_steps = nwc * nsub", "H.profile_mark(1)", f"for i in H.serial(n_steps + {span - 1}):"]
    body = _item("a", off["A"], span) + _item("b", off["B"], span) + _item("h", off["H"], span)
    run_h = ["H.hmx_run(job_h, b, s_h, w_h, hb_h, nh_h, hpg, groups, cancel=st.ctl[0])"]
    if plan["after"]["H"]:
        body += ["H.work_run(job_pipe, H.min(nb, workers), b, x, y, s0, s1, h0, c0, hpg, groups, n_chunks,",
                 "           do_b, s_b, w_b, hb_b, nh_b, do_a, s_a, w_a, hb_a, nh_a)", "if do_h == 1:", "    " + run_h[0], "    H.wait_hmx_run()"]
    else:
        body += ["if do_h == 1:", "    " + run_h[0], "H.work_run(job_pipe, H.min(nb, workers), b, x, y, s0, s1, h0, c0, hpg, groups, n_chunks,",
                 "           do_b, s_b, w_b, hb_b, nh_b, do_a, s_a, w_a, hb_a, nh_a)", "if do_h == 1:", "    H.wait_hmx_run()"]
    return "\n".join([ind[:12] + x for x in L] + [ind + x for x in body])


def kernel(derived_text, plan, shape_tag=""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import lag
    t = derived_text
    assert re.search(r"^HMXM = 2$", t, re.M) and re.search(r"^FOLD = 1$", t, re.M) and re.search(r"^MZ = 1$", t, re.M) and re.search(r"^ZRD = 0$", t, re.M)
    t = t.replace('"""BATCH 2', f'"""BATCH C (dev-sched-allops-c-20261221): outer schedule written by tileweave/tw_llm/steps/lag_programs/mamba2.py from the lag plan '
                  f'{json.dumps({k: plan[k] for k in ("off", "after", "order", "slots", "hpw", "window")}, sort_keys=True)} {shape_tag}.\nBATCH 2', 1)
    assert t.count("\nSLOTS = 3\n") == 1
    t = t.replace("\nSLOTS = 3\n", f"\nSLOTS = {plan['slots']}\nHPW = {plan['hpw']}             # heads per worker per step (lag plan)\nSJ = 6 * HPW\n")
    for w in SLOT_BUFS:
        n = t.count(f"{w}=H.alloc_vtcm((SLOTS, JOBS,")
        assert n == 1, w
        t = t.replace(f"{w}=H.alloc_vtcm((SLOTS, JOBS,", f"{w}=H.alloc_vtcm((SLOTS, SJ,")
    for w in HEAD_TEMPS:
        t, n = re.subn(rf"\b{w}=H.alloc_vtcm\(\(JOBS,", f"{w}=H.alloc_vtcm((SJ,", t)
        assert n == 1, w
    assert t.count("H.fill(b.mt[0:SLOTS, 0:JOBS, 0:32, 32:64], 0.0)") == 1
    t = t.replace("H.fill(b.mt[0:SLOTS, 0:JOBS, 0:32, 32:64], 0.0)", "H.fill(b.mt[0:SLOTS, 0:SJ, 0:32, 32:64], 0.0)")
    # phase A / B: per-head slot entries and DMA'd temps are indexed by the head of the step j (= tid when HPW = 1)
    for fn in ("phase_a", "phase_b"):
        a, e = _func(t, fn)
        f = t[a:e]
        f = f.replace(f"def {fn}(tid, b,", f"def {fn}(tid, j, b,")
        for w in SLOT_BUFS:
            f = f.replace(f"b.{w}[s, tid", f"b.{w}[s, j")
        for w in HEAD_TEMPS:
            f = f.replace(f"b.{w}[tid]", f"b.{w}[j]").replace(f"b.{w}[tid,", f"b.{w}[j,")
        f = f.replace("m_rec(tid, b, s,", "m_rec(j, b, s,").replace("m_diag(tid, b, s,", "m_diag(j, b, s,")
        assert "[s, tid" not in f, fn
        t = t[:a] + f + t[e:]
    for fn in ("m_rec", "m_diag"):                        # their first argument only indexes the slot entry of the head
        a, e = _func(t, fn)
        assert re.findall(r"\btid\b", t[a:e]).count("tid") == 1 + t[a:e].count("b.mt[s, tid"), fn
    # job_pipe from the plan
    a, e = _func(t, "job_pipe")
    calls = {"B": CALL_B, "A": CALL_A}
    if plan.get("outline", "none") == "calls":           # dev-ssd-kda: each block call its own C function (lowering rule region_outline, as generate.py)
        calls = {v: "\n".join(x if not x.strip().startswith(("tf = phase_b", "phase_a(")) else x[:12] + "with H.outline():\n    " + x for x in c.split("\n"))
                 for v, c in calls.items()}
    body = "\n".join(calls[v] for v in plan["order"])
    t = t[:a] + JOB.replace("{BODY}", body).replace("{ORDER}", " -> ".join(plan["order"])).replace("{HPW}", str(plan["hpw"])) + t[e:]
    # the step loop from the plan
    for old in ("        nsub = (nb + workers - 1) // workers\n", "            n_steps = nwc * nsub\n"):
        assert t.count(old) == 1
        t = t.replace(old, "")
    s0 = t.index("            # pipeline: run i executes")
    s1 = t.index("        H.profile_mark(2)", s0)
    t = t[:s0] + loop(plan) + "\n" + t[s1:]
    main = t.split("def mamba2_prefill(")[1]
    assert not re.search(r"\blag (==|=|-) ", main), "old lag code left"
    return t
