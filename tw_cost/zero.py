"""Coefficients that use no timing of the target operator.

fa_prefill  : matrix / transfer / dispatch / call costs from a fit on GEMM prefill (another operator); every vector block =
              static HVX packet count of its loop body in the compiled object * CPP cycles per packet / clock.
gemm_prefill: no second operator in the data determines the matrix cost (attention is vector-bound: its fit leaves it at the
              prior), so it is swept over HMX_CYCLES; DMA = nominal LPDDR5X-10667 x 64 bit; vector blocks = packet counts;
              dispatch from the attention fit.  Selection is reported for every sweep value.
Packet counts: hexagon-llvm-objdump of the policy-compiled objects + scripts/packets.py of dev-t7-cost-solver-20261215 (static/)."""
CORE_MHZ, HMX_MHZ = 2112.0, 1785.6
CPP = 2.0                     # assumed cycles per packet of one HVX thread (swept 1..4 in the evaluation)
HMX_CYCLES = (1, 2, 4, 8, 16)  # swept: cycles of one 32x32x32 FP16 tile product
DMA_US_PER_KIB = 1024 / (10667e6 * 8) * 1e6
# softmax worker, 16 four-row groups per 64-row block: BC320 (5 chunks) 174 + 4*36 packets per group, BC512 (8) 211 + 7*36
_g5, _g8 = 174 + 4 * 36, 211 + 7 * 36
_chunk = (_g8 - _g5) / 3
FA_PACKETS = {"vector:prepare_q_pair": 22, "vector:prepare_q": 22, "vector:prepare_v": 36, "vector:prepare_k_col": 4 * 130 + 15,
              "vector:prepare_k_tile": (4 * 130 + 15) / 4, "vector:store_vtcm": 38 / 4, "vector:store_ddr": 38 / 4,
              "vector:softmax_row": 16 * (_g5 - 5 * _chunk) + 68, "vector:softmax_v4": 16 * _chunk}
for _v in ("softmax_v1", "softmax_quad0", "softmax_quad", "softmax_tv"): FA_PACKETS["vector:" + _v] = FA_PACKETS["vector:softmax_v4"]
FA_PACKETS["vector:softmax_row_v1"] = FA_PACKETS["vector:softmax_row"]
GEMM_PACKETS = {"vector:pack_act1": 22 * 8, "vector:pack_act2": 22 * 8, "vector:unpack_vtcm": 7, "vector:unpack_ddr": 7}

def fa_theta(keys, gemm, cpp=CPP):
    o = {k: p * cpp / CORE_MHZ for k, p in FA_PACKETS.items()}
    o.update({k: gemm[k] for k in ("matrix:hmx_tile", "matrix:hmx_out", "transfer:dma_kib")}); o["coordinator:hmx_lead_tile"] = gemm["matrix:hmx_tile"]
    for k in ("dispatch_stream", "dispatch_attend"): o["coordinator:" + k] = gemm["coordinator:dispatch"]
    o["coordinator:call"] = gemm["coordinator:call"]
    return [o.get(k, 0.0) for k in keys]

def gemm_theta(keys, hmx_cycles, dispatch_us, cpp=CPP):
    o = {k: p * cpp / CORE_MHZ for k, p in GEMM_PACKETS.items()}
    o.update({"matrix:hmx_tile": hmx_cycles / HMX_MHZ, "transfer:dma_kib": DMA_US_PER_KIB, "coordinator:dispatch": dispatch_us})
    return [o.get(k, 0.0) for k in keys]
