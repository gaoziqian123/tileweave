"""dsa_indexer written with serial semantics (TileWeave input draft).

Unlike the other four, the worker bodies of the hand version (job_hmx 57-108, job_hvx 111-165) are ~85% *protocol*
(claim loops, spin waits, atomic cells, ring indices) and ~15% compute.  The protocol is what TileWeave would have to
generate; the compute is re-stated below as three small vector blocks whose bodies are lifted from job_hvx
(kernel.py:128, 157-162, 146) -- this is the one place where "worker bodies are reused verbatim" does not hold
(the lines are copied, but they are cut out of the claim loop).
"""
from tilelang.hexagon import language as H
from tw import language as W

f16, f32 = "float16", "float32"
ROW = H.layout.row_major()
AT = H.layout.tile32(zip=2, tile_order="row")
WT = H.layout.tile32(zip=2, tile_order="column")


@W.block(out={"kt": W.buf(f16, WT, shape=lambda k: (k.shape[1], k.shape[0]))},         # [dim][keys] weight tiles
         unit="k_tile_column", unit_size=32)                                           # NEED(D3): block whose items are claimed dynamically (here: columns of 32)
def pack_k(tid, nworkers, k, kt, c):                                                    # lifted from kernel.py:127-128
    H.convert_layout(k[c * 32:c * 32 + 32, :].transpose(1, 0), kt[:, c * 32:c * 32 + 32])


@W.block(out={"qa": W.buf(f16, AT, shape=lambda q: q.shape),                            # [heads][dim]
              "wa": W.buf(f16, AT, shape=lambda w: (32, w.shape[0]), init=0.0)},        # NEED(D8): rows 1..31 stay zero (hand: fill at entry, kernel.py:188)
         unit="token")
def pack_qw(tid, nworkers, q, w, qa, wa, heads):                                        # lifted from 157-162 (q[tq] and w[tq] are the slices of this token)
    for r in H.serial(heads // 32):
        H.convert_layout(q[r * 32:r * 32 + 32, :], qa[r * 32:r * 32 + 32, :])
    zero = H.broadcast(0.0, shape=(64,), dtype="float16")
    for e in H.serial(0, heads, 32):
        H.zip_store(wa[0:2, e:e + 32], H.load_vector(w[e:e + 32]), zero)


@W.block(writes=("res",), unit="token")
def epilogue(tid, nworkers, R, mask, res):                                              # kernel.py:146
    H.widen_add(dst=res[:], src=R[0, :], addend=mask[:])


# ENTRY-BEGIN
@W.kernel(mode="stream")                                                                # NEED(D1): one matrix thread + vector workers, hmx_run mode
def dsa_indexer_prefill(q, k, w, mask, res, tokens=960, keys=4096, heads=64, dim=128, group=32):
    W.scales(unit=1.0)                                                                  # NEED(D2): H.hmx_scales, required by hmx_product
    kt = pack_k(k)                                                                      # once; claimed by chunks of 2 columns
    for t in W.each(tokens, ring=W.RING_MAX):                                           # NEED(D4): token loop is a stream; ring depths = what capacity allows (hand: qr=8, o_ring=26)
        qa, wa = pack_qw(q[t], w[t])
        for g in W.tiles(keys, size=group * 32):                                        # tail group handled by the generator (hand: 103-107)
            X = W.matmul(qa, kt[:, g], store="relu", scales=1.0)                        # NEED(D2): relu store; X is a sequence-local temp (D5)
            R[:, g] = W.matmul(wa, X, scales=1.0)                                       # NEED(D5): previous product as rhs; R = [32][keys], row 0 valid
        epilogue(R, mask[t], res[t])
# ENTRY-END
