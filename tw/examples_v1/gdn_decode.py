"""GDN decode, serial semantics: one vector block; the per-token recurrence is inside the worker."""
from __future__ import annotations

from tilelang.hexagon import language as H
from tw import language as TW

ROW = H.layout.row_major()


@H.inline
def dot128(a, b):
    acc = H.load_vector(a[:32]) * H.load_vector(b[:32])
    for d in H.unroll(32, 128, 32):
        acc = H.add(acc, H.load_vector(a[d:d + 32]) * H.load_vector(b[d:d + 32]), numeric="fp32_mul_then_add")
    return H.extract(H.reduce_sum(acc, axis=0, order="descending_tree", keepdims=True), 0)


@TW.block(scratch={"state": TW.buf("float32", ROW, shape=lambda nworkers, v_heads: (H.min(nworkers, v_heads), 128, 128))},
          writes=("S1", "output"), work=lambda v_heads: v_heads,
          threads=lambda nworkers, v_heads: H.min(nworkers, v_heads))
def gdn_decode_worker(tid, nworkers, Q, K, V, gates, betas, S0, S1, output, state, tokens, k_heads, v_heads):
    S = state[tid]
    q = H.alloc_local((128,), "float32")
    k = H.alloc_local((128,), "float32")
    v = H.alloc_local((128,), "float32")
    u = H.alloc_local((128,), "float32")
    o = H.alloc_local((128,), "float32")
    H.annotate_layout({q: ROW, k: ROW, v: ROW, u: ROW, o: ROW})
    for hv in H.serial(tid, v_heads, nworkers):
        hk = hv % k_heads
        H.copy(dst=S, src=S0[hv])
        for t in H.serial(tokens):
            H.copy(dst=q, src=Q[hk, t], cast="float32", numeric="rebias_compat")
            H.copy(dst=k, src=K[hk, t], cast="float32", numeric="rebias_compat")
            H.copy(dst=v, src=V[hv, t], cast="float32", numeric="rebias_compat")
            decay = H.exp(H.scalar_cast(gates[hv, t], "float32", numeric="gate_compat"), numeric="libm_expf")
            beta = H.scalar_cast(betas[hv, t], "float32", numeric="gate_compat")
            qk = dot128(q, k)
            sk = H.vector(shape=(128,), dtype="float32", init=0)
            oq = H.vector(shape=(128,), dtype="float32", init=0)
            for dk in H.serial(128):
                kk = H.broadcast(k[dk], "float32", shape=(128,))
                qq = H.broadcast(q[dk], "float32", shape=(128,))
                sv = H.load_vector(S[dk, :128])
                sk = H.add(sk, kk * sv, numeric="fp32_mul_then_add")
                oq = H.add(oq, qq * sv, numeric="fp32_mul_then_add")
            aa = H.broadcast(decay, "float32", shape=(128,))
            bb = H.broadcast(beta, "float32", shape=(128,))
            qkv = H.broadcast(qk, "float32", shape=(128,))
            uu = bb * (H.load_vector(v[:128]) - aa * sk)
            H.store_vector(u[:128], uu)
            # logical rounding boundary; the backend decides whether a physical materialize instruction / barrier is needed.
            old = H.round_to(aa * oq, "float32")
            update = H.round_to(qkv * uu, "float32")
            H.store_vector(o[:128], H.round_to(old + update, "float32"))
            H.copy(dst=output[hv, t], src=o, cast="float16", numeric="qf32_convert")
            for dk in H.serial(128):
                kk = H.broadcast(k[dk], "float32", shape=(128,))
                H.store_vector(S[dk, :128], aa * H.load_vector(S[dk, :128]) + kk * H.load_vector(u[:128]))
        H.copy(dst=S1[hv], src=S)


@TW.kernel
def gdn_decode(Q: H.Tensor, K: H.Tensor, V: H.Tensor, gates: H.Tensor, betas: H.Tensor,
               S0: H.Tensor, S1: H.Tensor, output: H.Tensor, tokens=1, k_heads=16, v_heads=32):
    TW.reserve_vtcm(2 * 1024 * 1024)
    gdn_decode_worker(Q, K, V, gates, betas, S0, S1, output, tokens, k_heads, v_heads)
