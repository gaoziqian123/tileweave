"""GDN prefill as a step serial program, in the split of kernel_m6 (tilelang/examples/hexagon/gdn_prefill_v3/kernel_m6.py).

Serial meaning (one value head h, chunks of 64 tokens in order):

    raw state  = fetch_state(S0[h])                    # staged in the chunk "-1" slot of the Q / K row buffers
    state, sr  = p_state_pack(raw state)
    for c in chunks:
        graw, braw = fetch_gb(gates, betas, c)         # one copy for all heads of a group (worker 0)
        qr, kr, vr = fetch_qkv(Q, K, V, c)
        p1a; hmx_kk; p1b; hmx_h1; p2; p3; hmx_h2; p4; p5; store_out; hmx_h3; p6
    S1[h] = store_state(sr)

Heads are independent; one worker owns one head of a group (GROUP = workers = 6).  Everything below is data: no block name appears in
program.py / solve.py / generate.py.  Block code: blocks/gdn/<name>.py (hand = verbatim kernel_m6 text, p3 = derived pick); see sources.json.

Per block: engine (vector = one worker per head, matrix = the matrix engine for all heads of a group, transfer = DMA of the worker that owns the
head, or of worker 0 for the whole group if shared), place (pre / chunk / post), reads / writes (buffers of the record b, or DDR tensors),
"@prev" = the value of the chunk before (the pre block's value for chunk 0), call = text with {fields} the generator fills per instance.
"""
ENTRY = "gdn_prefill"
GROUP = 6                                      # workers = heads per group
HEADS = "32"
CHUNK = 64
CHUNKS = "tokens // 64"
SIGNATURE = ("Q: H.Tensor, K: H.Tensor, V: H.Tensor,\n                gates: H.Tensor, betas: H.Tensor, S0: H.Tensor,\n                S1: H.Tensor, output: H.Tensor, workers=6, "
             "tokens: H.Dynamic(max=1024, multiple_of=64) = 960, trace_buffers=False, profile_phases=False, skip=0, nodma=0")
TENSORS = ["Q", "K", "V", "gates", "betas", "S0", "S1", "output"]
BLOCK_DIR = "blocks/gdn"
SOURCE = "tilelang/examples/hexagon/gdn_prefill_v3/kernel_m6.py"

# buffers of the record b: shape (G = groups of the plan, SLOT = 2 slots by chunk parity), dtype, layout name of the preamble.
# slot: "chunk" = slot c % 2 of chunk c (the chunk "-1" of the pre blocks is slot 1).  shared: one copy for the whole group (written by worker 0).
BUFFERS = {
    "qr": dict(shape="(G, 2, GROUP, 64, 128)", dtype="float32", layout="ROW", slot="chunk"),
    "kr": dict(shape="(G, 2, GROUP, 64, 128)", dtype="float32", layout="ROW", slot="chunk"),
    "vr": dict(shape="(G, 2, GROUP, 64, 128)", dtype="float32", layout="ROW", slot="chunk"),
    "sr": dict(shape="(G, GROUP, 128, 128)", dtype="float32", layout="ROW"),
    "out": dict(shape="(G, GROUP, 64, 128)", dtype="float32", layout="ROW"),
    "graw": dict(shape="(G, 2, 64, GROUP)", dtype="float32", layout="ROW", slot="chunk", shared=True),
    "braw": dict(shape="(G, 2, 64, GROUP)", dtype="float32", layout="ROW", slot="chunk", shared=True),
    "gv": dict(shape="(G, GROUP, 64)", dtype="float32", layout="ROW"),
    "beta": dict(shape="(G, GROUP, 64)", dtype="float32", layout="ROW"),
    "scan": dict(shape="(G, GROUP, 64)", dtype="float32", layout="ROW"),
    "gamma": dict(shape="(G, GROUP, 64)", dtype="float16", layout="ROW"),
    "lam": dict(shape="(2, G, GROUP, 64)", dtype="float32", layout="ROW", slot="chunk"),
    "lamh": dict(shape="(G, GROUP, 64)", dtype="float16", layout="ROW"),
    "decay_a": dict(shape="(G, GROUP, 64, 64)", dtype="float16", layout="ROW"),
    "q": dict(shape="(G, GROUP, 64, 128)", dtype="float16", layout="R128"),
    "qp": dict(shape="(G, GROUP, 64, 128)", dtype="float16", layout="R128"),
    "k": dict(shape="(G, GROUP, 64, 128)", dtype="float16", layout="R128"),
    "kp": dict(shape="(G, GROUP, 64, 128)", dtype="float16", layout="R128"),
    "ktw": dict(shape="(G, GROUP, 128, 64)", dtype="float16", layout="W64"),
    "kc": dict(shape="(G, 2, GROUP, 64, 128)", dtype="float16", layout="B64", slot="chunk"),
    "state": dict(shape="(G, GROUP, 128, 128)", dtype="float16", layout="B128"),
    "kk": dict(shape="(G, GROUP, 64, 64)", dtype="float16", layout="R64"),
    "qk": dict(shape="(G, GROUP, 64, 64)", dtype="float16", layout="R64"),
    "vi": dict(shape="(G, GROUP, 64, 128)", dtype="float16", layout="R128"),
    "oi": dict(shape="(G, GROUP, 64, 128)", dtype="float16", layout="R128"),
    "inv": dict(shape="(G, GROUP, 64, 64)", dtype="float16", layout="R64"),
    "a": dict(shape="(G, GROUP, 64, 64)", dtype="float16", layout="R64"),
    "vp": dict(shape="(G, GROUP, 64, 128)", dtype="float16", layout="B64"),
    "delta": dict(shape="(G, GROUP, 64, 128)", dtype="float16", layout="B64"),
    "dt": dict(shape="(G, GROUP, 128, 64)", dtype="float16", layout="DT"),
    "oa": dict(shape="(G, GROUP, 64, 128)", dtype="float16", layout="R128"),
    "su": dict(shape="(G, GROUP, 128, 128)", dtype="float16", layout="S128"),
    "l10": dict(shape="(G, GROUP, 32, 32)", dtype="float16", layout="ONE"),
    "neg": dict(shape="(G, GROUP, 32, 32)", dtype="float16", layout="ONE"),
    "prod": dict(shape="(G, GROUP, 32, 32)", dtype="float16", layout="ONE"),
    "kh": dict(shape="(GROUP, 64, 128)", dtype="float16", layout="ROW", temp=True),     # per worker thread, inside p1a only
    "scales": dict(shape="(1024,)", dtype="float16", layout="ROW", temp=True),           # HMX scale vector, filled once
}

# {n}: heads of the group;  {lp}, {bf}: slot of the instance's chunk;  {has_next}: the instance's chunk is not the last;  {start}: first token of the
# instance's chunk;  {hb}: first head of the group;  {head}: the worker's head.
BLOCKS = [
    dict(name="fetch_state", engine="transfer", place="pre", reads=["S0"], writes=["qr", "kr"], call="fetch_state(tid, b, S0, g, {head})"),
    dict(name="p_state_pack", engine="vector", place="pre", reads=["qr", "kr"], writes=["sr", "state"], call="p_state_pack(tid, b, g)"),
    dict(name="fetch_gb", engine="transfer", place="chunk", reads=["gates", "betas"], writes=["graw", "braw"], call="fetch_gb(b, gates, betas, g, {bf}, {hb}, {n}, {start})"),
    dict(name="fetch_qkv", engine="transfer", place="chunk", reads=["Q", "K", "V"], writes=["qr", "kr", "vr"], call="fetch_qkv(tid, b, Q, K, V, g, {bf}, {hb}, {start})"),
    dict(name="p1a", engine="vector", place="chunk", reads=["graw", "braw", "kr"], writes=["gv", "beta", "scan", "gamma", "lam", "lamh", "k", "kp", "kc", "ktw"],
         call="p1a(tid, b, g, {lp}, {bf})"),
    dict(name="hmx_kk", engine="matrix", place="chunk", reads=["k", "ktw"], writes=["kk"], call="hmx_kk(b, g, {n})",
         work=dict(tile_mul=16, tile_out=4)),
    dict(name="p1b", engine="vector", place="chunk", reads=["gamma", "lamh", "qr"], writes=["q", "qp", "decay_a"], call="p1b(tid, b, g, {bf})"),
    dict(name="hmx_h1", engine="matrix", place="chunk", reads=["kp", "state@prev", "q", "ktw", "qp"], writes=["vi", "qk", "oi"], call="hmx_h1(b, g, {n})",
         work=dict(tile_mul=56, tile_out=14)),
    dict(name="p2", engine="vector", place="chunk", reads=["kk", "decay_a", "beta"], writes=["l10", "inv", "neg"], call="p2(tid, b, g)"),
    dict(name="p3", engine="vector", place="chunk", reads=["vr", "vi", "beta", "qk", "decay_a"], writes=["vp", "a"], call="p3(tid, b, g, {bf})"),
    dict(name="hmx_h2", engine="matrix", place="chunk", reads=["l10", "inv", "neg", "vp", "a", "qp", "state@prev", "oi"], writes=["prod", "inv", "delta", "oa", "oi"],
         call="hmx_h2(b, g, {n})", work=dict(tile_mul=58, tile_out=24)),
    dict(name="p4", engine="vector", place="chunk", reads=["decay_a", "delta"], writes=["dt"], call="p4(tid, b, g)"),
    dict(name="p5", engine="vector", place="chunk", reads=["oi", "oa"], writes=["out"], call="p5(tid, b, g)"),
    dict(name="store_out", engine="transfer", place="chunk", reads=["out"], writes=["output"], call="H.dma_submit(dst=output[{start}:{start} + 64, {head}, :], src=b.out[g, tid])",
         source="kernel_m6.py:548 (inline in job_hvx)"),
    dict(name="hmx_h3", engine="matrix", place="chunk", reads=["dt", "kc"], writes=["su"], call="hmx_h3(b, g, {n}, {lp}, 0)", work=dict(tile_mul=32, tile_out=16),
         unused=["k", "ktw", "kk"]),                                       # its second loop (kk of the next chunk) runs 0 times here: hmx_kk is a block of its own
    dict(name="p6", engine="vector", place="chunk", reads=["lam", "su", "sr@prev"], writes=["sr", "state"], call="p6(tid, b, g, {lp}, {has_next}, 0)"),
    dict(name="store_state", engine="transfer", place="post", reads=["sr"], writes=["S1"], call="H.dma_submit(dst=S1[{head}], src=b.sr[g, tid])",
         source="kernel_m6.py:563 (inline in job_hvx)"),
]

# Prices of one instance (one head, one chunk) on v81 phone, µs.  Vector blocks: single-phase device sessions of dev-gdn-prefill-v3-20261210 (status.txt
# lines 179, 240, 257: T960, no DMA, no HMX, the handshake skeleton subtracted; 90 group steps per run) divided by 90; p3: the derived pick's own
# price (dev-block-derive3-20261220 pick-gdn-v3.json).  p_state_pack: not measured alone, estimated (a part of the "p1a + state pack" number).
# Matrix blocks: tile counts x calib-H (matrix:hmx_tile, matrix:hmx_out).  These are prices for the model, not results.
PRICES = {"p_state_pack": 6.0, "p1a": (201.0 - 36.0) / 90, "p1b": 122.0 / 90, "p2": 225.0 / 90, "p3": 1.114, "p4": 81.0 / 90, "p5": 81.0 / 90, "p6": 259.0 / 90}
# Code between the blocks: one step of the resident form (barrier through atomics; skeleton 90 µs over 285 steps at T960), one step of the
# stepjob form (work_run fork / join + hmx_run start and wait: coordinator:dispatch_stream + hmx_block of dev-gdn-outer-20261218/calib/outer.json),
# DMA submit (coordinator:dma_submit), start of the kernel.
FORM_PRICES = {"resident_step": 0.30, "stepjob_step": 0.28 + 0.34, "dma_submit": 0.12, "call": 5.0}
SHAPES = [256, 512, 960, 1024, 2048]
# once before the step loop (main thread), after the record is allocated
INIT = ["H.hmx_scales(b.scales[0:128], 1.0)"]
WORKER_PROLOGUE = ["H.stack_budget(16384)", "H.dma_lean_queue()"]           # kernel_m6.py:437-438
