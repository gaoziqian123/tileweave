"""Data of the block functions of examples/gemm_pack_weight.py (tw_front/lang.py).  No cost model exists for this program yet."""
# data of the kernel functions of the blocks (tw_front/lang.py BLOCK_ABI): names, order, padding, grain; moved out of the example
BLOCK_ABI = {
    "tr_rt16": dict(names=dict(x="src", y="dst"), i=dict(multiple=32), j=dict(multiple=32), pad=dict(y=dict(rows=None))),
}
