@H.inline
def gdn_p3_w1(tid, nworkers, v, ks, beta, vp, rows, qk, decay, a):
    count = H.align_up(rows, 32) // 4
    for g in H.serial(H.ceildiv(count, 16)):
        ra1 = H.load_vector(beta[g * 64:g * 64 + 64])
        for p in H.serial(g * 16 + (tid + nworkers - g * 16 % nworkers) % nworkers, H.min(g * 16 + 16, count), nworkers):
            ia3 = H.min(p * 4, rows - 1)
            ia10 = H.min(p * 4 + 1, rows - 1)
            ia16 = H.min(p * 4 + 2, rows - 1)
            ia23 = H.min(p * 4 + 3, rows - 1)
            ba2 = H.broadcast(ra1[(H.min(p * 4, rows - 1)) % 64], "float32", shape=(64,))
            ba9 = H.broadcast(ra1[(H.min(p * 4 + 1, rows - 1)) % 64], "float32", shape=(64,))
            ba15 = H.broadcast(ra1[(H.min(p * 4 + 2, rows - 1)) % 64], "float32", shape=(64,))
            ba22 = H.broadcast(ra1[(H.min(p * 4 + 3, rows - 1)) % 64], "float32", shape=(64,))
            for u in H.serial(128 // 64):
                va4 = H.load_vector(v[ia3, u * 64:u * 64 + 64])
                wa5l = H.local_vector_array(shape=(4, 32), dtype="float32")
                wa5 = wa5l.reshape(2, 64)
                H.copy(dst=wa5[0:2, 0:64], src=ks[p * 4:p * 4 + 2, u * 64:u * 64 + 64], cast="float32", numeric="unzip_f16_f32")
                va6 = H.load_vector(wa5[0, :64])
                va11 = H.load_vector(v[ia10, u * 64:u * 64 + 64])
                va12 = H.load_vector(wa5[1, :64])
                va17 = H.load_vector(v[ia16, u * 64:u * 64 + 64])
                wa18l = H.local_vector_array(shape=(4, 32), dtype="float32")
                wa18 = wa18l.reshape(2, 64)
                H.copy(dst=wa18[0:2, 0:64], src=ks[p * 4 + 2:p * 4 + 2 + 2, u * 64:u * 64 + 64], cast="float32", numeric="unzip_f16_f32")
                va19 = H.load_vector(wa18[0, :64])
                va24 = H.load_vector(v[ia23, u * 64:u * 64 + 64])
                va25 = H.load_vector(wa18[1, :64])
                va7 = va4 - va6
                va8 = H.qf32_mul(ba2, va7)
                va13 = va11 - va12
                va14 = H.qf32_mul(ba9, va13)
                va20 = va17 - va19
                va21 = H.qf32_mul(ba15, va20)
                va26 = va24 - va25
                va27 = H.qf32_mul(ba22, va26)
                H.zip_store(vp[p * 4:p * 4 + 2, u * 64:u * 64 + 64], va8, va14, numeric="qf32_state")
                H.zip_store(vp[p * 4 + 2:p * 4 + 2 + 2, u * 64:u * 64 + 64], va21, va27, numeric="qf32_state")
            ib4 = H.min(p * 4, rows - 1)
            ib8 = H.min(p * 4 + 1, rows - 1)
            ib15 = H.min(p * 4 + 2, rows - 1)
            ib19 = H.min(p * 4 + 3, rows - 1)
            for u in H.serial(64 // 64):
                zb1 = H.local_vector_array(shape=(2, 64), dtype="float16")
                H.tile_load(zb1[0:2, :], qk[p * 4:p * 4 + 2, u * 64:u * 64 + 64])
                zb2 = H.local_vector_array(shape=(2, 64), dtype="float16")
                vb5 = H.load_vector(decay[ib4, u * 64:u * 64 + 64])
                vb9 = H.load_vector(decay[ib8, u * 64:u * 64 + 64])
                zb11 = H.local_vector_array(shape=(2, 64), dtype="float16")
                zb12 = H.local_vector_array(shape=(2, 64), dtype="float16")
                H.tile_load(zb12[0:2, :], qk[p * 4 + 2:p * 4 + 2 + 2, u * 64:u * 64 + 64])
                zb13 = H.local_vector_array(shape=(2, 64), dtype="float16")
                vb16 = H.load_vector(decay[ib15, u * 64:u * 64 + 64])
                vb20 = H.load_vector(decay[ib19, u * 64:u * 64 + 64])
                zb22 = H.local_vector_array(shape=(2, 64), dtype="float16")
                H.unzip_rows(zb2[0, :], zb2[1, :], zb1[0:2, :])
                vb3 = H.load_vector(zb2[0, :64])
                vb6 = vb3 * vb5
                vb7 = H.load_vector(zb2[1, :64])
                vb10 = vb7 * vb9
                H.zip_rows(zb11[0:2, :], vb6, vb10)
                H.unzip_rows(zb13[0, :], zb13[1, :], zb12[0:2, :])
                vb14 = H.load_vector(zb13[0, :64])
                vb17 = vb14 * vb16
                vb18 = H.load_vector(zb13[1, :64])
                vb21 = vb18 * vb20
                H.zip_rows(zb22[0:2, :], vb17, vb21)
                H.tile_store(a[p * 4:p * 4 + 2, u * 64:u * 64 + 64], zb11[0:2, :])
                H.tile_store(a[p * 4 + 2:p * 4 + 2 + 2, u * 64:u * 64 + 64], zb22[0:2, :])


@H.worker
def gdn_p3(tid, nworkers, v, ks, beta, vp, rows, qk, decay, a):
    H.stack_budget(65536)
    rows = H.scalar_cast(rows, "int32")
    gdn_p3_w1(tid, nworkers, v, ks, beta, vp, rows, qk, decay, a)


@H.inline
def p3(tid, b, g, bf):
    """derived (tileweave/tw_gen pick F_nRb4u1twl+nRb4u1t, dev-derive-fix-20261220): v' = beta (v - k S), a = qk * decay_a"""
    gdn_p3_w1(0, 1, b.vr[g, bf, tid], b.vi[g, tid], b.beta[g, tid], b.vp[g, tid], 64, b.qk[g, tid], b.decay_a[g, tid], b.a[g, tid])
