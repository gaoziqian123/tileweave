"""FlashAttention prefill, serial semantics (TileWeave stage-3 input).
The author states tile orders; TileWeave derives the schedule, slots, tickets, peeling,
physical layouts, HMX strides and DMA descriptors."""
from __future__ import annotations

from tilelang.hexagon import language as H
from tw import language as TW

ROW = H.layout.row_major()


@TW.fragment(out={"inverse": TW.buf("float16", ROW, shape=lambda: (padded_rows // 32, 32, 32), init=0)})
def build_inverse_diagonal(sums, inverse, rows):
    for first in H.serial(0, rows, 64):
        valid = H.min(64, rows - first)
        values = H.load_vector(sums[first:first + valid], shape=(64,), fill=0)
        reciprocal = H.broadcast(1.0, "float32", shape=(64,)) * H.inverse(values, numeric="hvx_f32")
        rounded = H.cast(reciprocal, "float16", numeric="qf32_convert")
        H.scatter_diagonal(inverse, first_row=first, values=rounded, valid_rows=valid)


@H.inline
def softmax_body(tid, nworkers, scores, probabilities, maxima, sums, diagonal, mask, scratch, rows, kv_rows, BC):
    count = H.ceildiv(H.ceildiv(rows, 64), nworkers)
    first, last = H.min(tid * count * 64, rows), H.min((tid + 1) * count * 64, rows)
    neg = H.broadcast_bits(0xFBFF, "float16", shape=(64,))
    log2e = H.broadcast_bits(0x3DC5, "float16", shape=(64,))
    threshold = H.broadcast_bits(0xCC00, "float16", shape=(64,))
    for base in H.serial(first, last, 64):
        previous = H.load_vector(maxima[base:base + 64])
        rowmax = neg
        rowsum = H.vector(shape=(64,), dtype="float16", init=0)
        for off in H.serial(0, H.min(64, last - base), 2):
            row = base + off
            max0, max1 = neg, neg
            for c in H.unroll(0, BC, 64):
              if c < kv_rows:
                valid = H.min(64, kv_rows - c)
                # a logical read of two rows gives shape=(2, 64); no dedicated physical row-pair API.
                values = H.load_vector(scores[row:row + 2, c:c + 64], shape=(2, 64), fill=neg)
                a, b = values[0], values[1]
                if H.present(mask):
                    ma = H.load_vector(mask[row // 4, c:c + 64], shape=(64,), fill=neg)
                    mb = H.load_vector(mask[(row + 1) // 4, c:c + 64], shape=(64,), fill=neg)
                    a = H.select((ma > threshold), a + ma * log2e, neg)
                    b = H.select((mb > threshold), b + mb * log2e, neg)
                if valid < 64:
                    a = H.keep(a, valid, fill=neg)
                    b = H.keep(b, valid, fill=neg)
                H.store_vector(scratch[tid, 0, c:c + 64], a)
                H.store_vector(scratch[tid, 1, c:c + 64], b)
                max0, max1 = H.max(max0, a), H.max(max1, b)
            seed0 = H.cast(H.broadcast(previous[off], "float32", shape=(1,)), "float16", numeric="qf32_convert")
            seed1 = H.cast(H.broadcast(previous[off + 1], "float32", shape=(1,)), "float16", numeric="qf32_convert")
            m0 = H.max(seed0, H.reduce_max(max0, axis=0, keepdims=True))
            m1 = H.max(seed1, H.reduce_max(max1, axis=0, keepdims=True))
            # insert_pair keeps rowmax register-resident: lanes off/off+1 take the
            # broadcast m0/m1 values, all other lanes keep the running rowmax.
            rowmax = H.insert_pair(rowmax, H.broadcast(m0, "float16", shape=(64,)),
                                   H.broadcast(m1, "float16", shape=(64,)), off)
            # two independent qf32 accumulation chains; must not be merged into another sum implementation.
            acc0 = H.vector(shape=(32,), dtype="qf32", init=0)
            acc1 = H.vector(shape=(32,), dtype="qf32", init=0)
            for c in H.unroll(0, BC, 64):
              if c < kv_rows:
                p0 = H.exp2(H.load_vector(scratch[tid, 0, c:c + 64]) - m0, numeric="hvx_f16")
                p1 = H.exp2(H.load_vector(scratch[tid, 1, c:c + 64]) - m1, numeric="hvx_f16")
                p0 = H.keep(p0, H.min(64, kv_rows - c), fill=0)
                p1 = H.keep(p1, H.min(64, kv_rows - c), fill=0)
                acc0 = H.sum_accumulate(acc0, p0, numeric="qf32")
                acc1 = H.sum_accumulate(acc1, p1, numeric="qf32")
                valid = H.min(64, kv_rows - c)
                H.zip_store(probabilities[row:row + 2, c:c + 64], p0, p1)
            s0, s1 = H.sum_finish(acc0), H.sum_finish(acc1)
            rowsum = H.insert_pair(rowsum,
                                   H.cast(H.broadcast(s0, "float32", shape=(64,)), "float16", numeric="qf32_convert"),
                                   H.cast(H.broadcast(s1, "float32", shape=(64,)), "float16", numeric="qf32_convert"), off)
        current = H.max(previous, H.cast(rowmax, "float32"))
        factor16 = H.exp2(H.cast(previous - current, "float16", numeric="qf32_convert"), numeric="hvx_f16")
        factor = H.cast(factor16, "float32")
        row_sums = H.cast(rowsum, "float32")
        H.store_vector(sums[base:base + 64], H.load_vector(sums[base:base + 64]) * factor + row_sums)
        H.store_vector(maxima[base:base + 64], current)
        H.scatter_diagonal(diagonal, first_row=base, values=factor16, valid_rows=H.min(64, rows - base))


@TW.block(out={"probabilities": TW.buf("float16", TW.tile_layout(order="row", padded=True), shape=lambda scores: scores.shape),
               "diagonal": TW.buf("float16", ROW, shape=lambda: (padded_rows // 32, 32, 32), init=0)},
          scratch={"scratch": TW.buf("float16", ROW, shape=lambda nworkers, BC: (nworkers, 2, H.align_up(BC, 128)))},
          updates=("maxima", "sums"), tail="split", pad_tail=("probabilities@rows",), work=lambda rows: H.ceildiv(rows, 64))
def softmax_worker(tid, nworkers, scores, probabilities, maxima, sums, diagonal, mask, scratch, rows, kv_rows, BC):
    rows = H.scalar_cast(rows, "int32")
    kv_rows = H.scalar_cast(kv_rows, "int32")
    if kv_rows == BC:
        softmax_body(tid, nworkers, scores, probabilities, maxima, sums, diagonal, mask, scratch, rows, BC, BC)
    else:
        softmax_body(tid, nworkers, scores, probabilities, maxima, sums, diagonal, mask, scratch, rows, kv_rows, BC)


@TW.block(out={"packed": TW.buf("float16", TW.tile_layout(order="row", padded=True), shape=lambda: (padded_rows, 128))}, tail="split", pad_tail=("packed",),
          work=lambda q_rows: q_rows * 2)
def prepare_q(tid, nworkers, raw, packed, q_rows, layout):
    # read [4 GQA heads, token, D] as the logical [token, 4 heads, D], then pack.
    for row in H.serial(tid * 2, q_rows * 4, nworkers * 2):
        token, head = row // 4, row % 4
        H.convert_layout(raw[head:head + 2, token, :], packed[row:row + 2, :], layout=layout)


@TW.block(out={"k_tiles": TW.buf("float16", TW.tile_layout(order="row", inner_transpose=True), shape=lambda k_raw: k_raw.shape)}, tail="split",
          work=lambda kv_rows: H.ceildiv(kv_rows, 32) * 4)
def prepare_k(tid, nworkers, k_raw, k_tiles, kv_rows, layout):
    total = H.ceildiv(kv_rows, 32) * 4
    chunk = H.ceildiv(total, nworkers)
    first = H.min(tid * chunk, total)
    last = H.min((tid + 1) * chunk, total)
    if first < last:
        H.convert_layout(k_raw, k_tiles, layout=layout, tiles=H.region(first, last - first), valid_rows=kv_rows, fill=0, packing="scatter_f16_tiles")


@TW.block(out={"v_tiles": TW.buf("float16", TW.tile_layout(order="column"), shape=lambda v_raw: v_raw.shape)}, tail="split",
          work=lambda kv_rows: H.ceildiv(kv_rows, 32) * 16)
def prepare_v(tid, nworkers, v_raw, v_tiles, kv_rows, layout):
    for pair in H.serial(tid, H.ceildiv(kv_rows, 32) * 16, nworkers):
        H.convert_layout(v_raw[2 * pair:2 * pair + 2, :], v_tiles[2 * pair:2 * pair + 2, :], layout=layout,
                         valid_rows=kv_rows - 2 * pair, fill=0)


@TW.block(writes=("dst",), tail="split", work=lambda tokens: tokens)
def store_output(tid, nworkers, src, dst, tokens):
    # src is the logical [tokens * 4, dim] O_ROW32 tile plane (row = token * 4 +
    # head); dst is the [4, tokens, dim] FP32 row-major head slice of the
    # output. Each token plane is independent, so workers split the token axis.
    # unpack_pair_f16_f32 lowers each packed zip2 register to both FP32 rows at
    # once (the per-block core of the handwritten unpack_f16_f32 path).
    for t in H.serial(tid, tokens, nworkers):
        H.copy(dst=dst[0:4, t, :], src=src[t * 4:t * 4 + 4, :], cast="float32", numeric="unpack_pair_f16_f32")


@TW.kernel
def fa_prefill(Q: H.Tensor, K: H.Tensor, V: H.Tensor, mask: H.Tensor, output: H.Tensor, seq: H.Dynamic(max=1024) = 960, scale=0.0883883476):
    qk_scale = H.scalar_cast(H.scalar("float32", scale) * H.scalar("float32", 1.4426950408889634), "float16", numeric="ieee_rne")
    padded_rows = H.align_up(qb.size * 4, 32)
    for kv_head in TW.each(8):
        for qb in TW.tiles(seq):
            rows = H.align_up(qb.valid * 4, 32)
            q_raw = TW.fetch(Q[kv_head * 4:kv_head * 4 + 4, qb, :], shape=(4, qb.size, 128), clip=True)
            q = prepare_q(q_raw, qb.valid, q.layout)
            m = TW.state((H.align_up(padded_rows, 64),), "float32", init=-10000.0)
            l = TW.state((H.align_up(padded_rows, 64),), "float32", init=0.0)
            O = TW.state((padded_rows, 128), "float16", layout=TW.tile_layout(order="column", padded=True), init=0)
            for kb in TW.tiles(seq):
                k_raw = TW.fetch(K[kv_head, kb, :], shape=(kb.size, 128), clip=True)
                v_raw = TW.fetch(V[kv_head, kb, :], shape=(kb.size, 128), clip=True)
                k = prepare_k(k_raw, kb.valid, k.layout)
                v = prepare_v(v_raw, kb.valid, v.layout)
                S = TW.matmul(q, k, transpose_rhs=True, scale=qk_scale, out_layout=TW.tile_layout(order="row", padded=True), valid_m=rows, valid_n=kb.valid, valid_k=128)
                mk = TW.fetch(mask[qb, kb], shape=(qb.size, kb.size), clip=True, optional=True, fill=0)
                P, d = softmax_worker(S, m, l, mk, qb.valid * 4, kb.valid, kb.size)
                O = TW.matmul(P, v, prefix=(d, O), valid_m=rows, valid_n=128, valid_k=kb.valid)
            inverse = build_inverse_diagonal(l, rows)
            O_row = TW.matmul(prefix=(inverse, O), shape=(padded_rows, 128), out_layout=TW.tile_layout(order="row", padded=True), valid_m=rows, valid_n=128, valid_k=0)
            store_output(O_row[:qb.valid * 4, :], output[kv_head * 4:kv_head * 4 + 4, qb, :], qb.valid)
