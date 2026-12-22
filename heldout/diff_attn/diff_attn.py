"""Differential attention prefill (held-out operator), serial semantics (TileWeave input).
out[h] = softmax(Q1 K1^T s + mask) V - lam * softmax(Q2 K2^T s + mask) V, s = 1/sqrt(128), V width 256.
Worker bodies: the FlashAttention prefill bodies of this project (copied, not imported), with the GQA packing
(4 query heads per row block) removed and the value / output width 256; a new combine-and-store block."""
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
                values = H.load_vector(scores[row:row + 2, c:c + 64], shape=(2, 64), fill=neg)
                a, b = values[0], values[1]
                if H.present(mask):
                    ma = H.load_vector(mask[row, c:c + 64], shape=(64,), fill=neg)
                    mb = H.load_vector(mask[row + 1, c:c + 64], shape=(64,), fill=neg)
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
            rowmax = H.insert_pair(rowmax, H.broadcast(m0, "float16", shape=(64,)),
                                   H.broadcast(m1, "float16", shape=(64,)), off)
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
          work=lambda q_rows: q_rows)
def prepare_q(tid, nworkers, raw, packed, q_rows, layout):
    for row in H.serial(tid * 2, q_rows, nworkers * 2):
        H.convert_layout(raw[row:row + 2, :], packed[row:row + 2, :], layout=layout)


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


@TW.block(out={"rows32": TW.buf("float32", ROW, shape=lambda: (padded_rows, 256))}, tail="split", work=lambda tokens: tokens)
def unpack_rows(tid, nworkers, src, rows32, tokens):
    # the normalised first map, [rows, 256] O_ROW32 tile plane -> FP32 rows (unpack_pair_f16_f32 takes a row pair)
    for t in H.serial(tid * 2, tokens, nworkers * 2):
        H.copy(dst=rows32[t:t + 2, :], src=src[t:t + 2, :], cast="float32", numeric="unpack_pair_f16_f32")


@TW.block(writes=("dst",), scratch={"pair": TW.buf("float32", ROW, shape=lambda nworkers: (nworkers, 2, 256))},
          tail="split", work=lambda tokens: tokens)
def store_combine(tid, nworkers, first, second, dst, pair, lam, tokens):
    # dst[t, :] = first[t, :] - lam * second[t, :] in FP32; first = FP32 rows of the normalised first map,
    # second = the normalised second map as an O_ROW32 tile plane (unpacked a row pair at a time)
    lv = H.broadcast(lam, "float32", shape=(32,))
    for t in H.serial(tid * 2, tokens, nworkers * 2):
        H.copy(dst=pair[tid, 0:2, :], src=second[t:t + 2, :], cast="float32", numeric="unpack_pair_f16_f32")
        for r in H.serial(H.min(2, tokens - t)):
            for c in H.unroll(0, 256, 32):
                H.store_vector(dst[t + r, c:c + 32],
                               H.load_vector(first[t + r, c:c + 32]) - lv * H.load_vector(pair[tid, r, c:c + 32]))


@TW.kernel
def diff_attn(Q1: H.Tensor, Q2: H.Tensor, K1: H.Tensor, K2: H.Tensor, V: H.Tensor, mask: H.Tensor, output: H.Tensor,
              lam: float, seq: H.Dynamic(max=1024) = 960, heads=12, scale=0.0883883476):
    qk_scale = H.scalar_cast(H.scalar("float32", scale) * H.scalar("float32", 1.4426950408889634), "float16", numeric="ieee_rne")
    padded_rows = H.align_up(qb.size, 32)
    for h in TW.each(heads):
        for qb in TW.tiles(seq):
            rows = H.align_up(qb.valid, 32)
            q1_raw = TW.fetch(Q1[h, qb, :], shape=(qb.size, 128), clip=True)
            q2_raw = TW.fetch(Q2[h, qb, :], shape=(qb.size, 128), clip=True)
            q1 = prepare_q(q1_raw, qb.valid, q1.layout)
            q2 = prepare_q(q2_raw, qb.valid, q2.layout)
            m1 = TW.state((H.align_up(padded_rows, 64),), "float32", init=-10000.0)
            l1 = TW.state((H.align_up(padded_rows, 64),), "float32", init=0.0)
            O1 = TW.state((padded_rows, 256), "float16", layout=TW.tile_layout(order="column", padded=True), init=0)
            m2 = TW.state((H.align_up(padded_rows, 64),), "float32", init=-10000.0)
            l2 = TW.state((H.align_up(padded_rows, 64),), "float32", init=0.0)
            O2 = TW.state((padded_rows, 256), "float16", layout=TW.tile_layout(order="column", padded=True), init=0)
            for kb in TW.tiles(seq):
                k1_raw = TW.fetch(K1[h, kb, :], shape=(kb.size, 128), clip=True)
                k2_raw = TW.fetch(K2[h, kb, :], shape=(kb.size, 128), clip=True)
                v_raw = TW.fetch(V[h, kb, :], shape=(kb.size, 256), clip=True)
                k1 = prepare_k(k1_raw, kb.valid, k1.layout)
                k2 = prepare_k(k2_raw, kb.valid, k2.layout)
                v = prepare_v(v_raw, kb.valid, v.layout)
                S1 = TW.matmul(q1, k1, transpose_rhs=True, scale=qk_scale, out_layout=TW.tile_layout(order="row", padded=True), valid_m=rows, valid_n=kb.valid, valid_k=128)
                S2 = TW.matmul(q2, k2, transpose_rhs=True, scale=qk_scale, out_layout=TW.tile_layout(order="row", padded=True), valid_m=rows, valid_n=kb.valid, valid_k=128)
                mk = TW.fetch(mask[qb, kb], shape=(qb.size, kb.size), clip=True, optional=True, fill=0)
                P1, d1 = softmax_worker(S1, m1, l1, mk, qb.valid, kb.valid, kb.size)
                P2, d2 = softmax_worker(S2, m2, l2, mk, qb.valid, kb.valid, kb.size)
                O1 = TW.matmul(P1, v, prefix=(d1, O1), valid_m=rows, valid_n=256, valid_k=kb.valid)
                O2 = TW.matmul(P2, v, prefix=(d2, O2), valid_m=rows, valid_n=256, valid_k=kb.valid)
            inv1 = build_inverse_diagonal(l1, rows)
            R1 = TW.matmul(prefix=(inv1, O1), shape=(padded_rows, 256), out_layout=TW.tile_layout(order="row", padded=True), valid_m=rows, valid_n=256, valid_k=0)
            first = unpack_rows(R1[:qb.valid, :], qb.valid)
            inv2 = build_inverse_diagonal(l2, rows)
            R2 = TW.matmul(prefix=(inv2, O2), shape=(padded_rows, 256), out_layout=TW.tile_layout(order="row", padded=True), valid_m=rows, valid_n=256, valid_k=0)
            store_combine(first, R2[:qb.valid, :], output[h, qb, :], lam, qb.valid)
