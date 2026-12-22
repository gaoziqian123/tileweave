@H.inline
def p2(tid, b, g):
    """64x64 unit lower inverse: two 32x32 diagonal blocks + operands of inv10 (upstream gdn_build_inv_l_blocks /
    gdn_invert_lower_32x32): the inverse is built as tile vectors (rows 2r, 2r+1 in one register); row pair r
    accumulates -sum_k L[t][2k, 2k+1] * inv[2k, 2k+1] in qf32 (even-lane and odd-lane products separately),
    rounds once to FP16, then the unit diagonal is inserted."""
    inv_rows = H.local_vector_array(shape=(16, 64), dtype="float16")
    lower = H.local_vector_array(shape=(64, 64), dtype="float16")
    beta_half = half(H.load_vector(b.beta[g, tid, :64]))
    one = H.broadcast_bits(15360, "float16", shape=(64,))
    zero64 = H.broadcast_bits(0, "float16", shape=(64,))
    zq64 = H.broadcast(0.0, "float32", shape=(64,))
    zq32 = H.broadcast(0.0, "float32", shape=(32,))
    for p in H.serial(32):
        kz = H.local_vector_array(shape=(2, 64), dtype="float16")
        kl = H.local_vector_array(shape=(2, 64), dtype="float16")
        H.tile_load(kz[0:2, :], b.kk[g, tid, 2 * p:2 * p + 2, 0:64])
        H.unzip_rows(kl[0, :], kl[1, :], kz[0:2, :])
        H.store_vector(lower[2 * p, :64], (H.load_vector(kl[0, :64]) * H.load_vector(b.decay_a[g, tid, 2 * p, :64])) * beta_half[2 * p])
        H.store_vector(lower[2 * p + 1, :64], (H.load_vector(kl[1, :64]) * H.load_vector(b.decay_a[g, tid, 2 * p + 1, :64])) * beta_half[2 * p + 1])
    for r in H.serial(16):
        lz = H.local_vector_array(shape=(2, 64), dtype="float16")
        zz = H.local_vector_array(shape=(1, 64), dtype="float16")
        H.zip_rows(lz[0:2, :], lower[32 + 2 * r, :], lower[32 + 2 * r + 1, :])
        H.tile_store(b.l10[g, tid, 2 * r:2 * r + 2, 0:32], lz[0:1, :])
        H.store_vector(zz[0, :64], zero64)
        H.tile_store(b.inv[g, tid, 2 * r:2 * r + 2, 32:64], zz[0:1, :])
    for block in H.unroll(2):
        for r in H.serial(16):
            row0 = H.load_vector(lower[block * 32 + 2 * r, :64])
            row1 = H.load_vector(lower[block * 32 + 2 * r + 1, :64])
            acc0 = H.load_vector(zq64[:64])
            acc1 = H.load_vector(zq64[:64])
            for k in H.serial(r):
                ak = H.load_vector(inv_rows[k, :64])
                acc0 = H.qf32_sub(acc0, H.qf32_widen_mul(H.broadcast_pair(row0, block * 16 + k), ak, accumulate_dtype="float32"))
                acc1 = H.qf32_sub(acc1, H.qf32_widen_mul(H.broadcast_pair(row1, block * 16 + k), ak, accumulate_dtype="float32"))
            s0l = H.local_vector_array(shape=(2, 32), dtype="float32")
            s0 = s0l.reshape(1, 64)
            s1l = H.local_vector_array(shape=(2, 32), dtype="float32")
            s1 = s1l.reshape(1, 64)
            z0l = H.local_vector_array(shape=(2, 32), dtype="float32")
            z0 = z0l.reshape(1, 64)
            z1l = H.local_vector_array(shape=(2, 32), dtype="float32")
            z1 = z1l.reshape(1, 64)
            pml = H.local_vector_array(shape=(2, 32), dtype="float32")
            pm = pml.reshape(1, 64)
            H.store_vector(s0[0, :64], acc0)
            H.store_vector(s1[0, :64], acc1)
            H.store_vector(z0l[0, :32], H.qf32_add(H.load_vector(s0l[0, :32]), H.load_vector(s0l[1, :32])))
            H.store_vector(z0l[1, :32], zq32)
            a_even = H.insert_lanes(H.qf32_half_zip(H.load_vector(z0[0, :64]), accumulate_dtype="float16"), one, 4 * r, 1)
            H.store_vector(pm[0, :64], H.qf32_widen_mul(H.broadcast(row1[block * 32 + 2 * r], "float16", shape=(64,)), a_even, accumulate_dtype="float32"))
            H.store_vector(z1l[0, :32], zq32)
            H.store_vector(z1l[1, :32], H.qf32_sub(H.qf32_add(H.load_vector(s1l[0, :32]), H.load_vector(s1l[1, :32])), H.load_vector(pml[0, :32])))
            r1z = H.qf32_half_zip(H.load_vector(z1[0, :64]), accumulate_dtype="float16")
            t_out = H.insert_lanes(H.select_bits_zero(r1z, a_even, r1z), one, 4 * r + 3, 1)
            H.store_vector(inv_rows[r, :64], t_out)
            H.tile_store(b.inv[g, tid, block * 32 + 2 * r:block * 32 + 2 * r + 2, block * 32:block * 32 + 32], inv_rows[r:r + 1, :])
            if block == 1:
                ng = H.local_vector_array(shape=(1, 64), dtype="float16")
                H.store_vector(ng[0, :64], hf_sub(zero64, t_out))
                H.tile_store(b.neg[g, tid, 2 * r:2 * r + 2, 0:32], ng[0:1, :])
