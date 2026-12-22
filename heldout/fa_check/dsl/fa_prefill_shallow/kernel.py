"""DIAGNOSTIC COPY (dev-fa-realinput-20261210, not a deliverable): examples/hexagon/fa_prefill/kernel.py with
mma_mode="shallow" on the three P x V hmx_submit calls (in-loop prefix product, single-block product, final prefix
product); nothing else changed.  Purpose: test whether the deep HMX path selected for P x V causes the device error."""
from __future__ import annotations

from tilelang.hexagon import language as H

ROW = H.layout.row_major()


@H.inline
def alloc_fa_buffers(BR, BC, dim, workers, seq):
    rows = H.align_up(BR * 4, 32)
    # Every reusable FA plane follows the two-slot block % 2 generation.
    slots = 2
    return H.record(
        q_raw=H.alloc_vtcm((4, BR, dim), "float16"),
        q=H.alloc_vtcm((rows, dim), "float16"),
        k_raw=H.alloc_vtcm((2, BC, dim), "float16"),
        v_raw=H.alloc_vtcm((2, BC, dim), "float16"),
        k=H.alloc_vtcm((2, BC, dim), "float16"),
        v=H.alloc_vtcm((2, BC, dim), "float16"),
        scores=H.alloc_vtcm((2, rows, BC), "float16"),
        probabilities=H.alloc_vtcm((2, rows, BC), "float16"),
        output=H.alloc_vtcm((2, rows, dim), "float16"),
        output_row=H.alloc_vtcm((rows, dim), "float16"),
        diagonal=H.alloc_vtcm((2, rows // 32, 32, 32), "float16"),
        inverse=H.alloc_vtcm((rows // 32, 32, 32), "float16"),
        maxima=H.alloc_vtcm((H.align_up(rows, 64),), "float32"),
        sums=H.alloc_vtcm((H.align_up(rows, 64),), "float32"),
        scratch=H.alloc_vtcm((workers, 2, H.align_up(BC, 128)), "float16"),
        mask=H.alloc_vtcm((4, BR, BC), "float16"),
    )


@H.inline
def dma_cache(slots):
    cache = H.record(source=H.alloc_scalar_array(slots, "int32"),
                     ready=H.alloc_ticket_array(slots, engine="dma"),
                     next=H.scalar("int32", 0))
    H.fill(cache.source, -1)
    return cache


@H.inline
def prefetch_kv(K, V, mask, b, head, q_start, seq, BR, BC, mask_cache):
    transfers = H.record(k=H.alloc_ticket_array(2, engine="dma"),
                         v=H.alloc_ticket_array(2, engine="dma"),
                         mask=H.alloc_ticket_array(2, engine="dma"),
                         mask_slot=H.alloc_scalar_array(2, "int32"),
                         K=K, V=V, source_mask=mask, buffers=b, head=head,
                         q_start=q_start, seq=seq, BR=BR, BC=BC, cache=mask_cache)
    H.fill(transfers.mask_slot, 0)
    prefetch_next(transfers, block=0, limit=H.ceildiv(seq, BC))
    prefetch_next(transfers, block=1, limit=H.ceildiv(seq, BC))
    return transfers


@H.inline
def prefetch_next(transfers, block, limit):
    if block < limit:
        slot = block % 2
        start = block * transfers.BC
        count = H.min(transfers.BC, transfers.seq - start)
        b = transfers.buffers
        transfers.k[slot] = H.dma_submit(dst=b.k_raw[slot, :count, :],
                                       src=transfers.K[transfers.head, start:start + count, :],
                                       slot=slot, rows=count, row_elements=128,
                                       src_offset=(transfers.head * transfers.seq + start) * 256,
                                        dst_offset=slot * transfers.BC * 256, src_stride=256, dst_stride=256,
                                       completion="wait_dma")
        transfers.v[slot] = H.dma_submit(dst=b.v_raw[slot, :count, :],
                                       src=transfers.V[transfers.head, start:start + count, :],
                                       slot=slot, rows=count, row_elements=128,
                                       src_offset=(transfers.head * transfers.seq + start) * 256,
                                        dst_offset=slot * transfers.BC * 256, src_stride=256, dst_stride=256,
                                       completion="wait_dma")
        if H.present(transfers.source_mask):
            cache = transfers.cache
            found = H.scalar("int32", -1)
            for i in H.serial(4):
                if cache.source[i] == start:
                    found = i
            if found < 0:
                found = cache.next % 4
                cache.next += 1
                q_rows = H.min(transfers.BR, transfers.seq - transfers.q_start)
                cache.ready[found] = H.dma_submit(
                    dst=b.mask[found, :q_rows, :count],
                    src=transfers.source_mask[transfers.q_start:transfers.q_start + q_rows, start:start + count],
                    slot=found, rows=q_rows, row_elements=count,
                    src_offset=(transfers.q_start * transfers.seq + start) * 2,
                    dst_offset=found * transfers.BR * transfers.BC * 2, src_stride=transfers.seq * 2,
                    dst_stride=transfers.BC * 2, completion="wait_dma")
                cache.source[found] = start
            transfers.mask[slot] = cache.ready[found]
            transfers.mask_slot[slot] = found


@H.inline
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
                # 逻辑读取两行，得到shape=(2, 64)；不用专门的物理行对API。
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
            # 两条独立qf32累加链，禁止合并成另一种sum实现。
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


@H.worker
def softmax_worker(tid, nworkers, scores, probabilities, maxima, sums, diagonal, mask, scratch, rows, kv_rows, BC):
    rows = H.scalar_cast(rows, "int32")
    kv_rows = H.scalar_cast(kv_rows, "int32")
    if kv_rows == BC:
        softmax_body(tid, nworkers, scores, probabilities, maxima, sums, diagonal, mask, scratch, rows, BC, BC)
    else:
        softmax_body(tid, nworkers, scores, probabilities, maxima, sums, diagonal, mask, scratch, rows, kv_rows, BC)


@H.worker
def prepare_q(tid, nworkers, raw, packed, q_rows, layout):
    # 将[4个GQA head, token, D]按逻辑[token, 4个head, D]读取，再打包。
    for row in H.serial(tid * 2, q_rows * 4, nworkers * 2):
        token, head = row // 4, row % 4
        H.convert_layout(raw[head:head + 2, token, :], packed[row:row + 2, :], layout=layout)


@H.worker
def prepare_k(tid, nworkers, k_raw, k_tiles, kv_rows, layout):
    total = H.ceildiv(kv_rows, 32) * 4
    chunk = H.ceildiv(total, nworkers)
    first = H.min(tid * chunk, total)
    last = H.min((tid + 1) * chunk, total)
    if first < last:
        H.convert_layout(k_raw, k_tiles, layout=layout, tiles=H.region(first, last - first), valid_rows=kv_rows, fill=0, packing="scatter_f16_tiles")


@H.worker
def prepare_v(tid, nworkers, v_raw, v_tiles, kv_rows, layout):
    for pair in H.serial(tid, H.ceildiv(kv_rows, 32) * 16, nworkers):
        H.convert_layout(v_raw[2 * pair:2 * pair + 2, :], v_tiles[2 * pair:2 * pair + 2, :], layout=layout,
                         valid_rows=kv_rows - 2 * pair, fill=0)


@H.worker
def store_output(tid, nworkers, src, dst, tokens):
    # src is the logical [tokens * 4, dim] O_ROW32 tile plane (row = token * 4 +
    # head); dst is the [4, tokens, dim] FP32 row-major head slice of the
    # output. Each token plane is independent, so workers split the token axis.
    # unpack_pair_f16_f32 lowers each packed zip2 register to both FP32 rows at
    # once (the per-block core of the handwritten unpack_f16_f32 path).
    for t in H.serial(tid, tokens, nworkers):
        H.copy(dst=dst[0:4, t, :], src=src[t * 4:t * 4 + 4, :], cast="float32", numeric="unpack_pair_f16_f32")


@H.prim_func
def fa_prefill(Q: H.Tensor, K: H.Tensor, V: H.Tensor, mask: H.Tensor, output: H.Tensor, seq: H.Dynamic(max=1024) = 960, BR=192, BC=320, workers=6, scale=0.0883883476):
    H.annotate_layout({Q: ROW, K: ROW, V: ROW, mask: ROW, output: ROW})
    # 普通 inline helper 展开为独立分配，不生成运行时 FA 黑盒。
    b = alloc_fa_buffers(BR=BR, BC=BC, dim=128, workers=workers, seq=seq)
    # self host boundary: FP32 scale * FP32 log2(e), then the FP16 HMX scale.
    qk_scale = H.scalar_cast(H.scalar("float32", scale) * H.scalar("float32", 1.4426950408889634),
                              "float16", numeric="ieee_rne")
    H.fill(b.diagonal, 0)
    H.fill(b.inverse, 0)
    # Physical layouts of the VTCM buffers; they depend on the block sizes.
    padded_rows = (BR * 4 + 31) // 32 * 32
    Q32 = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=8192, byte_column_stride=2048, slot_plane_stride=padded_rows * 256, slot_bytes=padded_rows * 256, padded_rows=padded_rows)
    K32 = H.layout.physical_tile32(zip=2, tile_order="row", inner_transpose=True, byte_row_stride=8192, byte_column_stride=2048, slot_plane_stride=BC * 256, slot_bytes=BC * 256)
    V32 = H.layout.physical_tile32(zip=2, tile_order="column", byte_row_stride=2048, byte_column_stride=BC * 64, slot_plane_stride=BC * 256, slot_bytes=BC * 256)
    # One score/probability plane is padded_rows * BC * sizeof(FP16).
    S32 = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=BC * 64, byte_column_stride=2048, slot_plane_stride=padded_rows * BC * 2, slot_bytes=padded_rows * BC * 2, padded_rows=padded_rows)
    O32 = H.layout.physical_tile32(zip=2, tile_order="column", byte_row_stride=2048, byte_column_stride=padded_rows * 64, slot_plane_stride=padded_rows * 256, slot_bytes=padded_rows * 256, padded_rows=padded_rows)
    O_ROW32 = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=8192, byte_column_stride=2048, slot_plane_stride=padded_rows * 256, slot_bytes=padded_rows * 256, padded_rows=padded_rows)
    H.annotate_layout({b.q: Q32, b.k: K32, b.v: V32, b.scores: S32, b.probabilities: S32,
                       b.output: O32, b.output_row: O_ROW32})
    for kv_head in H.serial(0, 8):
        for q_start in H.serial(0, seq, BR):
            mask_cache = dma_cache(slots=4)
            q_rows = H.min(BR, seq - q_start)
            rows = H.align_up(q_rows * 4, 32)
            if q_rows < BR:
                for mslot in H.serial(4):
                    H.fill(b.mask[mslot, :H.ceildiv(H.align_up(q_rows * 4, 32), 4), :], 0)
            # Qwen3 GQA maps four query heads to one KV head.  Keep the DMA
            # source and the four-head VTCM staging contract identical to the
            # self kernel: [kv_head*4:kv_head*4+4, q_start:q_start+q_rows, :].
            qt = H.dma_submit(dst=b.q_raw, src=Q[kv_head * 4:kv_head * 4 + 4,
                                                   q_start:q_start + q_rows, :],
                              slot=0, rows=4, row_elements=q_rows * 128,
                              src_offset=(kv_head * 4 * seq + q_start) * 256,
                              dst_offset=0, src_stride=seq * 256,
                               dst_stride=BR * 256, completion="wait_dma")
            transfers = prefetch_kv(K, V, mask, b, kv_head, q_start, seq, BR, BC, mask_cache)
            H.wait_dma(qt)
            if q_rows == BR:
                H.work_run(prepare_q, workers, b.q_raw, b.q, BR, Q32)
            else:
                H.fill(b.q[:H.align_up(q_rows * 4, 32), :], 0)
                H.work_run(prepare_q, workers, b.q_raw, b.q, q_rows, Q32)
            head_slot = 0
            if seq > BC:
                H.fill(b.output[0, :H.align_up(q_rows * 4, 32), :], 0)
            # Slot1 is first a PV destination; all live tiles are overwritten
            # before it becomes a prefix source. Slot0 supplies the initial zero.
            if q_rows < BR:
                for pslot in H.serial(2):
                    H.fill(b.probabilities[pslot, :H.align_up(q_rows * 4, 32), :], 0)
            H.fill(b.maxima, -10000.0)
            H.fill(b.sums, 0.0)
            previous = 0
            qk_tickets = H.alloc_ticket_array(2, engine="hmx")
            H.wait_dma(transfers.k[0])
            if q_start == 0 or seq > BC:
                if seq >= BC:
                    H.work_run(prepare_k, workers, b.k_raw[0], b.k[0], BC, K32)
                else:
                    H.work_run(prepare_k, workers, b.k_raw[0], b.k[0], H.min(BC, seq), K32)
            qk_tickets[0] = H.hmx_submit(dst=b.scores[0], lhs=b.q, rhs=b.k[0], transpose_rhs=True,
                                       valid_m=rows, valid_n=H.min(BC, seq), valid_k=128, scale=qk_scale,
                                       slot=0, m_tiles=rows // 32, n_tiles=H.ceildiv(H.min(BC, seq), 32),
                                       k_tiles=4, lhs_row_stride=8192, rhs_col_stride=8192,
                                       dst_row_stride=BC * 64, dst_col_stride=2048, completion="wait_hmx")
            for block in H.serial(0, H.ceildiv(seq, BC)):
                slot, kv_rows = block % 2, H.min(BC, seq - block * BC)
                H.wait_dma(transfers.v[slot])
                if H.present(mask):
                    H.wait_dma(transfers.mask[slot])
                if q_start == 0 or seq > BC:
                    if kv_rows == BC:
                        H.work_run(prepare_v, workers, b.v_raw[slot], b.v[slot], BC, V32)
                    else:
                        H.work_run(prepare_v, workers, b.v_raw[slot], b.v[slot], kv_rows, V32)
                if block > 0:
                    pending_pv = H.hmx_submit(dst=b.output[1 - previous], lhs=b.probabilities[1 - slot], rhs=b.v[1 - slot],
                                             prefix=(b.diagonal[1 - slot], b.output[previous]), layout=O32,
                                             valid_m=rows, valid_n=128, valid_k=BC, slot=1 - slot,
                                             m_tiles=rows // 32, n_tiles=4, k_tiles=BC // 32,
                                             lhs_row_stride=BC * 64, rhs_col_stride=BC * 64,
                                             dst_row_stride=2048, dst_col_stride=padded_rows * 64,
                                             prefix_lhs_row_stride=2048, prefix_rhs_row_stride=2048,
                                             prefix_rhs_col_stride=padded_rows * 64, completion="wait_hmx", mma_mode="shallow")
                if block + 1 < H.ceildiv(seq, BC):
                    next_slot = 1 - slot
                    next_rows = H.min(BC, seq - (block + 1) * BC)
                    H.wait_dma(transfers.k[next_slot])
                    if next_rows == BC:
                        H.work_run(prepare_k, workers, b.k_raw[next_slot], b.k[next_slot], BC, K32)
                    else:
                        H.work_run(prepare_k, workers, b.k_raw[next_slot], b.k[next_slot], next_rows, K32)
                    qk_tickets[next_slot] = H.hmx_submit(dst=b.scores[next_slot], lhs=b.q, rhs=b.k[next_slot], transpose_rhs=True,
                                             valid_m=rows, valid_n=next_rows, valid_k=128, scale=qk_scale,
                                             slot=next_slot, m_tiles=rows // 32, n_tiles=H.ceildiv(next_rows, 32),
                                             k_tiles=4, lhs_row_stride=8192, rhs_col_stride=8192,
                                             dst_row_stride=BC * 64, dst_col_stride=2048, completion="wait_hmx")
                H.wait_hmx(qk_tickets[slot])
                # Separate call sites give full planes independent worker symbols.
                # Passing a dynamic valid count through a shared worker prevents
                # call-site constant propagation from retaining static unrolling.
                # These calls share m/l/O and the absolute ring slot; a tail is
                # a continuation of the same online softmax, not a new reduction.
                if q_rows == BR:
                    if kv_rows == BC:
                        H.work_run(softmax_worker, workers, b.scores[slot], b.probabilities[slot], b.maxima, b.sums,
                                   b.diagonal[slot], H.optional_region(mask, b.mask[transfers.mask_slot[slot]]), b.scratch, BR * 4, BC, BC)
                    else:
                        H.work_run(softmax_worker, workers, b.scores[slot], b.probabilities[slot], b.maxima, b.sums,
                                   b.diagonal[slot], H.optional_region(mask, b.mask[transfers.mask_slot[slot]]), b.scratch, BR * 4, kv_rows, BC)
                else:
                    if kv_rows == BC:
                        H.work_run(softmax_worker, workers, b.scores[slot], b.probabilities[slot], b.maxima, b.sums,
                                   b.diagonal[slot], H.optional_region(mask, b.mask[transfers.mask_slot[slot]]), b.scratch, q_rows * 4, BC, BC)
                    else:
                        H.work_run(softmax_worker, workers, b.scores[slot], b.probabilities[slot], b.maxima, b.sums,
                                   b.diagonal[slot], H.optional_region(mask, b.mask[transfers.mask_slot[slot]]), b.scratch, q_rows * 4, kv_rows, BC)
                if block > 0:
                    H.wait_hmx(pending_pv)
                    previous = 1 - previous
                prefetch_next(transfers, block + 2, H.ceildiv(seq, BC))
            final_slot = (H.ceildiv(seq, BC) - 1) % 2
            final_rows = seq - (H.ceildiv(seq, BC) - 1) * BC
            if seq <= BC:
                done = H.hmx_submit(dst=b.output[1 - previous], lhs=b.probabilities[final_slot], rhs=b.v[final_slot], layout=O32,
                                      valid_m=rows, valid_n=128, valid_k=final_rows, slot=final_slot,
                                      m_tiles=rows // 32, n_tiles=4, k_tiles=H.ceildiv(final_rows, 32),
                                      lhs_row_stride=BC * 64, rhs_col_stride=BC * 64,
                                      dst_row_stride=2048, dst_col_stride=padded_rows * 64, completion="wait_hmx", mma_mode="shallow")
            else:
                done = H.hmx_submit(dst=b.output[1 - previous], lhs=b.probabilities[final_slot], rhs=b.v[final_slot],
                                     prefix=(b.diagonal[final_slot], b.output[previous]), layout=O32,
                                     valid_m=rows, valid_n=128, valid_k=final_rows, slot=final_slot,
                                     m_tiles=rows // 32, n_tiles=4, k_tiles=H.ceildiv(final_rows, 32),
                                     lhs_row_stride=BC * 64, rhs_col_stride=BC * 64,
                                     dst_row_stride=2048, dst_col_stride=padded_rows * 64,
                                    prefix_lhs_row_stride=2048, prefix_rhs_row_stride=2048,
                                     prefix_rhs_col_stride=padded_rows * 64, completion="wait_hmx", mma_mode="shallow")
            H.wait_hmx(done)
            previous = 1 - previous
            build_inverse_diagonal(b.sums, b.inverse, rows=rows)
            done = H.hmx_submit(dst=b.output_row, prefix=(b.inverse, b.output[previous]), layout=O_ROW32,
                                valid_m=rows, valid_n=128, valid_k=0, slot=previous,
                                m_tiles=rows // 32, n_tiles=4, k_tiles=0,
                                lhs_row_stride=0, rhs_col_stride=0,
                                dst_row_stride=8192, dst_col_stride=2048,
                                prefix_lhs_row_stride=2048, prefix_rhs_row_stride=2048,
                                 prefix_rhs_col_stride=padded_rows * 64, completion="wait_hmx")
            H.wait_hmx(done)
            # Normalize writes row-tile zip2 storage; store unpacks it directly.
            # The column-tile accumulator is dead after normalize.
            if q_rows == BR:
                H.work_run(store_output, workers, b.output_row[:BR * 4, :],
                           output[kv_head * 4:kv_head * 4 + 4, q_start:q_start + BR, :], BR)
            else:
                H.work_run(store_output, workers, b.output_row[:q_rows * 4, :],
                            output[kv_head * 4:kv_head * 4 + 4, q_start:q_start + q_rows, :], q_rows)
    H.drain()
