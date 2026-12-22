"""gdn_decode written with serial semantics (TileWeave input draft, not parsed by anything yet).

Worker body: tilelang/examples/hexagon/gdn_decode/kernel.py:9-57 verbatim
(dot128 inline + gdn_decode_worker).  Only the block declaration is new.
"""
from tilelang.hexagon import language as H
from tw import language as W

ROW = H.layout.row_major()


# NEED: W.block with a per-worker private scratch that is *carried* across the
# block's own internal loops only (never visible to other blocks) -> `scratch=`
# already exists; the new part is `parallel=` (an upper bound on useful threads,
# here v_heads) because the worker distributes heads itself with
# serial(tid, v_heads, nworkers).
@W.block(
    scratch={"state": W.buf("float32", ROW, shape=lambda nworkers: (nworkers, 128, 128))},
    writes=("S1", "output"),
    parallel=lambda v_heads: v_heads,                 # NEED: thread-count cap
    work=lambda v_heads: v_heads,                     # work items; cost-model feature
)
def gdn_decode_worker(tid, nworkers, Q, K, V, gates, betas, S0, S1, output, state, tokens, k_heads, v_heads):
    ...   # body = kernel.py:18-57 verbatim (uses state[tid])


# ENTRY-BEGIN
@W.kernel
def gdn_decode(Q: H.Tensor, K: H.Tensor, V: H.Tensor, gates: H.Tensor, betas: H.Tensor,
               S0: H.Tensor, S1: H.Tensor, output: H.Tensor, tokens=1, k_heads=16, v_heads=32):
    W.reserve_vtcm(2 * 1024 * 1024)          # NEED: entry-level resource statement passed through (kernel.py:65)
    gdn_decode_worker(Q, K, V, gates, betas, S0, S1, output, tokens, k_heads, v_heads)
# ENTRY-END
