"""Cost model, kernel interface, on-chip buffers and generator data of the blocks of GDN prefill (the serial program and the formulas of its
blocks: examples/gdn_prefill.py).  Read by the step solver (solve.py) and the generator (generate.py) through serial_front.load(); runs in the
namespace of the tables of the serial program."""
# The kernel functions of the @block equations: buffer names and order, padding (tw_front/lang.py).  Read with ast: a literal.
BLOCK_ABI = {
    "gdn_sp":    dict(names=dict(x="raw", y="sr")),
    "tr_rt16":   dict(names=dict(x="src", y="dst"), pad=dict(y=dict(rows=None)), i=dict(multiple=32), j=dict(multiple=32)),
    "gdn_col":   dict(names=dict(x="raw", y="col")),
    "gdn_scan":  dict(names=dict(g="gv")),
    "gdn_pk":    dict(names=dict(x="src", l="lamh", t="tiles", tp="scaled", r="rows16", c="ctiles"), order="x t tp r l c", pad=dict(t=dict(rows=None), tp=dict(rows=None), c=dict(rows=None))),
    "gdn_pq":    dict(names=dict(x="src", l="lamh", t="tiles", tp="scaled"), order="x t tp l", pad=dict(t=dict(rows=None), tp=dict(rows=None))),
    "gdn_dc":    dict(names=dict(gi="gamma", gj="gamma", d="decay")),
    "gdn_l":     dict(pad=dict(y=dict(rows=None))),
    "gdn_gate":  dict(names=dict(u="ks", b="beta", y="vp")),
    "gdn_decay": dict(names=dict(x="qk", d="decay", y="a")),
    "gdn_d4":    dict(names=dict(x="delta", d="dl", y="h")),
    "gdn_o5":    dict(names=dict(a="oi", c="oa", y="out")),
    "gdn_s6":    dict(names=dict(S="sr", d="lam", e="su", y="sr")),
}
GROUP = 6                                      # workers = heads per group
LENGTH = dict(max=1024, default=960)            # of the kernel parameter
# Prices of one instance (one head, one chunk) on v81 phone, µs.  Vector blocks: single-phase device sessions of gdn-prefill-v3 (status.txt
# lines 179, 240, 257: T960, no DMA, no HMX, the handshake skeleton subtracted; 90 group steps per run) divided by 90; p3: the derived pick's own
# price (block-derive3 pick-gdn-v3.json).  p_state_pack: not measured alone, estimated (a part of the "p1a + state pack" number).
# Matrix blocks: tile counts x calib-H (matrix:hmx_tile, matrix:hmx_out).  These are prices for the model, not results.
PRICES = {"p_state_pack": 6.0, "p1a": (201.0 - 36.0) / 90, "p1b": 122.0 / 90, "p2": 225.0 / 90, "p3": 1.114, "p4": 81.0 / 90, "p5": 81.0 / 90, "p6": 259.0 / 90}
# Code between the blocks: one step of the resident form (barrier through atomics; skeleton 90 µs over 285 steps at T960), one step of the
# stepjob form (work_run fork / join + hmx_run start and wait: coordinator:dispatch_stream + hmx_block of gdn-outer/calib/outer.json),
# DMA submit (coordinator:dma_submit), start of the kernel.
FORM_PRICES = {"resident_step": 0.30, "stepjob_step": 0.28 + 0.34, "dma_submit": 0.12, "call": 5.0}
SHAPES = [256, 512, 960, 1024, 2048]
STACK = 32768                                  # bytes of stack for the values of a block.  HexTile counts candidates: 16384 puts the 32 x 128 float32 value of gdn_s6 in DDR

# data of the block generator (step_blocks.py): the tensors, the workers
KERNEL = {
    "tensors": {"Q": ("f32", "tokens", 16, 128), "K": ("f32", "tokens", 16, 128), "V": ("f32", "tokens", 32, 128), "gates": ("f32", "tokens", 32), "betas": ("f32", "tokens", 32),
                "S0": ("f32", 32, 128, 128), "S1": ("f32", 32, 128, 128), "output": ("f32", "tokens", 32, 128)},
    "workers": 6,
    "build": {"v79": ("-disable-handle-qfp",)},          # hexagon-clang -mllvm options of the package; the v81 package has none
}
TWO_SLOTS = ("kc", "lam")                      # written for the next chunk while the last reader of this chunk is still to come
