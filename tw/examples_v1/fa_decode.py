"""FlashAttention decode, serial semantics.  The KV pipeline lives inside the worker and is
opaque to TileWeave: the entry is one vector block with per-thread scratch."""
from __future__ import annotations

from tilelang.hexagon import language as H
from tw import language as TW

ROW = H.layout.row_major()


@H.inline
def qk32(q, keys, scale):
    # a Vector stands for logical elements, not for one physical register.
    scores = H.vector(shape=(32,), dtype="float32", init=0)
    # q does not change over the 32 row iterations; load each half once outside the loop, keeping the mpyacc order of every row.
    q0 = H.load_vector(q[0:64])
    q1 = H.load_vector(q[64:128])
    for row in H.unroll(0, 32, 4):
        # native_pair: these four accumulators are only initialised as a whole, accumulated by mpyacc and read by the x4 reduction;
        # with it the compiler skips the logical / native dual-track conversion; the native even/odd pair is always the authoritative state.
        acc0 = H.vector(shape=(64,), dtype="float32", init=0, layout="native_pair")
        acc1 = H.vector(shape=(64,), dtype="float32", init=0, layout="native_pair")
        acc2 = H.vector(shape=(64,), dtype="float32", init=0, layout="native_pair")
        acc3 = H.vector(shape=(64,), dtype="float32", init=0, layout="native_pair")
        # the same accumulation order as the original d loop: first [0:64), then [64:128).
        acc0 = H.mpyacc(acc0, H.load_vector(keys[row + 0, 0:64]), q0, accumulate_dtype="float32")
        acc1 = H.mpyacc(acc1, H.load_vector(keys[row + 1, 0:64]), q0, accumulate_dtype="float32")
        acc2 = H.mpyacc(acc2, H.load_vector(keys[row + 2, 0:64]), q0, accumulate_dtype="float32")
        acc3 = H.mpyacc(acc3, H.load_vector(keys[row + 3, 0:64]), q0, accumulate_dtype="float32")
        acc0 = H.mpyacc(acc0, H.load_vector(keys[row + 0, 64:128]), q1, accumulate_dtype="float32")
        acc1 = H.mpyacc(acc1, H.load_vector(keys[row + 1, 64:128]), q1, accumulate_dtype="float32")
        acc2 = H.mpyacc(acc2, H.load_vector(keys[row + 2, 64:128]), q1, accumulate_dtype="float32")
        acc3 = H.mpyacc(acc3, H.load_vector(keys[row + 3, 64:128]), q1, accumulate_dtype="float32")
        # four-way reduction: each acc pair first low + high into 32 lanes, then reduce_sum_f32x4 gives the 4 sums.
        four = H.reduce_sum_f32x4(acc0, acc1, acc2, acc3)
        scores = H.keep(scores, row, fill=four)
    return H.broadcast(scale, dtype="float32", shape=(32,)) * scores


@TW.block(scratch={"cache": TW.record(
    q=TW.buf("float16", ROW, shape=lambda nworkers: (nworkers, 4, 128)),
    k=TW.buf("float16", ROW, shape=lambda nworkers: (nworkers, 2, 64, 128)),
    v=TW.buf("float16", ROW, shape=lambda nworkers: (nworkers, 2, 64, 128)),
    mask=TW.buf("float16", ROW, shape=lambda nworkers: (nworkers, 2, 64), init=0),
    accumulator=TW.buf("float32", ROW, shape=lambda nworkers: (nworkers, 4, 128)))},
    writes=("output",), work=lambda heads: heads)
def attention_worker(tid, nworkers, Q, K, V, mask, output, cache, KV, heads, kv_heads, scale):
    band = H.ceildiv(heads, nworkers)
    first, last = H.min(tid * band, heads), H.min((tid + 1) * band, heads)
    head = first
    while head < last:
        G = heads // kv_heads
        kh = head // G
        group = H.min(H.min(G - head % G, last - head), 4)
        maximum = H.vector(shape=(4, 32), dtype="float32", init=-10000.0)
        sums = H.vector(shape=(4, 32), dtype="float32", init=0)
        H.fill(cache.accumulator[tid, :group, :], 0)
        H.fill(cache.k[tid], 0)
        qr = H.dma_submit(cache.q[tid, :group, :], Q[head:head + group, :])
        kr = H.alloc_ticket_array(2, engine="dma")
        vr = H.alloc_ticket_array(2, engine="dma")
        masks = H.alloc_ticket_array(2, engine="dma")
        blocks = H.ceildiv(KV, 64)
        for block in H.serial(0, H.min(2, blocks)):
            valid = H.min(64, KV - block * 64)
            kr[block] = H.dma_submit(cache.k[tid, block, :valid, :], K[kh, block * 64:block * 64 + valid, :])
            vr[block] = H.dma_submit(cache.v[tid, block, :valid, :], V[kh, block * 64:block * 64 + valid, :])
            if H.present(mask):
                masks[block] = H.dma_submit(cache.mask[tid, block, :valid], mask[block * 64:block * 64 + valid])
        H.wait_dma(qr)
        for block in H.serial(0, blocks):
            slot, start = block % 2, block * 64
            valid = H.min(KV - start, 64)
            H.wait_dma(kr[slot])
            H.wait_dma(vr[slot])
            if H.present(mask):
                H.wait_dma(masks[slot])
            for g in H.serial(0, group):
                s0 = qk32(cache.q[tid, g], cache.k[tid, slot, :32], scale)
                s1 = H.vector(shape=(32,), dtype="float32", init=0)
                if valid > 32:
                    s1 = qk32(cache.q[tid, g], cache.k[tid, slot, 32:64], scale)
                # concat joins logical elements; cast keeps shape=(64,), it does not return a physical Pair.
                scores = H.cast(H.concat((s0, s1), axis=0), "float16", numeric="qf32_convert")
                neg = H.broadcast_bits(0xFBFF, "float16", shape=(1,))
                if H.present(mask):
                    mv = H.replace_bits(H.load_vector(cache.mask[tid, slot, :64]), 0xFC00, 0xFBFF)
                    scores = scores + mv
                scores = H.keep(scores, valid, fill=neg)
                blockmax = H.broadcast(H.cast(H.reduce_max(scores, axis=0, keepdims=True), "float32"), "float32", shape=(32,))
                next_max = H.max(maximum[g], blockmax)
                log2e = H.broadcast_bits(0x3DC5, "float16", shape=(1,))
                diff = maximum[g] - next_max
                alpha16 = H.exp2(H.cast(diff, "float16", numeric="qf32_convert") * log2e, numeric="hvx_f16")
                alpha = H.cast(alpha16, "float32")
                maximum[g] = next_max
                # Keep scalar narrowing in the vector converter: next_max is
                # uniform; concat duplicates its32 lanes for the64-lane cast.
                next_max_half = H.cast(H.concat((next_max, next_max), axis=0), "float16", numeric="qf32_convert")
                probabilities = H.exp2((scores - next_max_half) * log2e, numeric="hvx_f16")
                probabilities = H.keep(probabilities, valid, fill=0)
                pf = H.cast(probabilities, "float32")  # 64 logical elements stay 64.
                ps = H.reduce_sum(pf, axis=0, numeric="halves_fp32_ascending", keepdims=True)
                sums[g] = sums[g] * alpha + H.broadcast(ps, "float32", shape=(32,))
                o = cache.accumulator[tid, g]
                # one whole row of 128 logical FP32 values; the lowering decides how many registers it takes.
                alpha_scalar = H.extract(alpha, 0)
                accumulator0 = H.vector(shape=(64,), dtype="float32", init=0, layout="native_pair")
                accumulator1 = H.vector(shape=(64,), dtype="float32", init=0, layout="native_pair")
                accumulator0 = H.load_vector(o[:64]) * alpha_scalar
                accumulator1 = H.load_vector(o[64:128]) * alpha_scalar
                # Keep the register-index bound explicit at its consumer.
                # This is the same valid extent, not a padded compute loop.
                for j in H.serial(0, valid):
                    # Explicit register extraction retains the probability
                    # vector as the source of HVX replicate, rather than a
                    # dynamically indexed scalar lane-array load.
                    p = H.broadcast(H.extract(probabilities, j), "float16", shape=(64,))
                    values0 = H.load_vector(cache.v[tid, slot, j, :64])
                    values1 = H.load_vector(cache.v[tid, slot, j, 64:128])
                    accumulator0 = H.mpyacc(accumulator0, values0, p, accumulate_dtype="float32")
                    accumulator1 = H.mpyacc(accumulator1, values1, p, accumulate_dtype="float32")
                H.store_vector(o[:64], accumulator0)
                H.store_vector(o[64:128], accumulator1)
            if block + 2 < blocks:
                future = (block + 2) * 64
                count = H.min(KV - future, 64)
                kr[slot] = H.dma_submit(cache.k[tid, slot, :count, :], K[kh, future:future + count, :])
                vr[slot] = H.dma_submit(cache.v[tid, slot, :count, :], V[kh, future:future + count, :])
                if H.present(mask):
                    masks[slot] = H.dma_submit(cache.mask[tid, slot, :count], mask[future:future + count])
        for g in H.serial(0, group):
            denominator = H.extract(sums[g], 0)
            inverse = H.broadcast(H.select_scalar(denominator == 0, 0.0, 1.0 / denominator), "float32", shape=(128,))
            H.store_vector(output[head + g, :128], H.load_vector(cache.accumulator[tid, g, :128]) * inverse)
        head += group


@TW.kernel
def fa_decode(Q: H.Tensor, K: H.Tensor, V: H.Tensor, mask: H.Tensor, output: H.Tensor,
              KV: H.Dynamic(max=1024) = 960, heads=32, kv_heads=8, scale=0.0883883476):
    attention_worker(Q, K, V, mask, output, KV, heads, kv_heads, scale)
