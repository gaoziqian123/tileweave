GROUP = 6      # heads per group; a batch holds two groups

ROW = H.layout.row_major()
R64 = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=4096,
    byte_column_stride=2048, slot_plane_stride=8192, slot_bytes=8192)
R128 = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=8192,
    byte_column_stride=2048, slot_plane_stride=16384, slot_bytes=16384)
S128 = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=8192,
    byte_column_stride=2048, slot_plane_stride=32768, slot_bytes=32768)
B128 = H.layout.physical_tile32(zip=2, tile_order="column", byte_row_stride=2048,
    byte_column_stride=8192, slot_plane_stride=32768, slot_bytes=32768)
B64 = H.layout.physical_tile32(zip=2, tile_order="column", byte_row_stride=2048,
    byte_column_stride=4096, slot_plane_stride=16384, slot_bytes=16384)
# K^T [d][t] as column-order weight tiles (same bytes as the inner-transposed
# row-order KT tiles of k [t][d] used with transpose_rhs in the original).
W64 = H.layout.physical_tile32(zip=2, tile_order="column", byte_row_stride=2048,
    byte_column_stride=8192, slot_plane_stride=16384, slot_bytes=16384)
ONE = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=2048,
    byte_column_stride=2048, slot_plane_stride=2048, slot_bytes=2048)
DT = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=4096,
    byte_column_stride=2048, slot_plane_stride=16384, slot_bytes=16384)


@H.inline
def half(x):
    return H.cast(x, "float16", numeric="qf32_convert")


@H.inline
def hf_sub(a, b):
    return H.sub(a, b, numeric="native_f16")


@H.inline
def prefix(v, carry):
    v = v + H.shift_lanes(v, 1)
    v = v + H.shift_lanes(v, 2)
    v = v + H.shift_lanes(v, 4)
    v = v + H.shift_lanes(v, 8)
    v = v + H.shift_lanes(v, 16)
    return v + carry


# ---- derived in-block code (tileweave/tw_derive -> tw_gen; dev-derive-allops3-20261221), rendered sources unchanged
# DERIVED gdn_d4 nRb2u1t sha256 72d4a0ff2385e994b8436c7e5096658799f99dca8176d56972a784770909cfbf
@H.inline
def gdn_d4_w1(tid, nworkers, delta, dl, h):
    c0000 = H.broadcast_bits(0x0000, "float16", shape=(64,))
    for p in H.serial(tid, 64 // 2, nworkers):
        i7 = (p * 2)
        i12 = (p * 2 + 1)
        b1 = H.broadcast(dl[p * 2], "float16", shape=(64,))
        b8 = H.broadcast(dl[p * 2 + 1], "float16", shape=(64,))
        for u in H.serial(64 // 64):
            z2 = H.local_vector_array(shape=(2, 64), dtype="float16")
            H.tile_load(z2[0:2, :], delta[p * 2:p * 2 + 2, u * 64:u * 64 + 64])
            z3 = H.local_vector_array(shape=(2, 64), dtype="float16")
            H.unzip_rows(z3[0, :], z3[1, :], z2[0:2, :])
            v4 = H.load_vector(z3[0, :64])
            v5 = v4 * b1
            v6 = H.select(b1 > c0000, v5, c0000)
            v9 = H.load_vector(z3[1, :64])
            v10 = v9 * b8
            v11 = H.select(b8 > c0000, v10, c0000)
            H.store_vector(h[i7, u * 64:u * 64 + 64], v6)
            H.store_vector(h[i12, u * 64:u * 64 + 64], v11)


# DERIVED gdn_dc nRb1u1nt sha256 407f685f5dae1a25774ba6305a40228d13505e0066b059ee974ee930a445502e
@H.inline
def gdn_dc_w1(tid, nworkers, gamma, decay):
    c3dc5 = H.broadcast_bits(0x3DC5, "float16", shape=(64,))
    ccf37 = H.broadcast_bits(0xCF37, "float16", shape=(64,))
    c0000 = H.broadcast_bits(0x0000, "float16", shape=(64,))
    c3c00 = H.broadcast_bits(0x3C00, "float16", shape=(64,))
    for p in H.serial(tid, 64 // 1, nworkers):
        i9 = (p * 1)
        b1 = H.broadcast(gamma[p * 1], "float16", shape=(64,))
        for u in H.serial(64 // 64):
            v2 = H.load_vector(gamma[u * 64:u * 64 + 64])
            v3 = b1 - v2
            v4 = v3 * c3dc5
            v5 = H.clamp(v4, ccf37, c0000, numeric="hvx_minmax")
            v6 = H.exp2(v5, numeric="hvx_f16_neg_fixed")
            v7 = H.keep(v6, H.max(0, H.min(64, p * 1 + 0 - (u) * 64)), fill=c3c00)
            v8 = H.keep(v7, H.max(0, H.min(64, p * 1 + 1 - (u) * 64)), fill=c0000)
            H.store_vector(decay[i9, u * 64:u * 64 + 64], v8)


# DERIVED gdn_o5 nRb4u1t sha256 9242d5a154888e8f15c2e3cfe0d5932837f75abb76b9d1cb82a3cb06f13255f3
@H.inline
def gdn_o5_w1(tid, nworkers, oi, oa, out):
    d0 = H.broadcast(0.08838834764831845, "float32", shape=(64,))
    for p in H.serial(tid, 64 // 4, nworkers):
        i13 = (p * 4)
        i22 = (p * 4 + 1)
        i35 = (p * 4 + 2)
        i44 = (p * 4 + 3)
        for u in H.serial(128 // 64):
            z1 = H.local_vector_array(shape=(2, 64), dtype="float16")
            H.tile_load(z1[0:2, :], oi[p * 4:p * 4 + 2, u * 64:u * 64 + 64])
            z2 = H.local_vector_array(shape=(2, 64), dtype="float16")
            z6 = H.local_vector_array(shape=(2, 64), dtype="float16")
            H.tile_load(z6[0:2, :], oa[p * 4:p * 4 + 2, u * 64:u * 64 + 64])
            z7 = H.local_vector_array(shape=(2, 64), dtype="float16")
            z23 = H.local_vector_array(shape=(2, 64), dtype="float16")
            H.tile_load(z23[0:2, :], oi[p * 4 + 2:p * 4 + 2 + 2, u * 64:u * 64 + 64])
            z24 = H.local_vector_array(shape=(2, 64), dtype="float16")
            z28 = H.local_vector_array(shape=(2, 64), dtype="float16")
            H.tile_load(z28[0:2, :], oa[p * 4 + 2:p * 4 + 2 + 2, u * 64:u * 64 + 64])
            z29 = H.local_vector_array(shape=(2, 64), dtype="float16")
            H.unzip_rows(z2[0, :], z2[1, :], z1[0:2, :])
            v3 = H.load_vector(z2[0, :64])
            v4 = H.cast(v3, "float32")
            v5 = v4
            H.unzip_rows(z7[0, :], z7[1, :], z6[0:2, :])
            v8 = H.load_vector(z7[0, :64])
            v9 = H.cast(v8, "float32")
            v10 = v9
            v11 = v5 + v10
            v12 = v11 * d0
            v14 = H.load_vector(z2[1, :64])
            v15 = H.cast(v14, "float32")
            v16 = v15
            v17 = H.load_vector(z7[1, :64])
            v18 = H.cast(v17, "float32")
            v19 = v18
            v20 = v16 + v19
            v21 = v20 * d0
            H.unzip_rows(z24[0, :], z24[1, :], z23[0:2, :])
            v25 = H.load_vector(z24[0, :64])
            v26 = H.cast(v25, "float32")
            v27 = v26
            H.unzip_rows(z29[0, :], z29[1, :], z28[0:2, :])
            v30 = H.load_vector(z29[0, :64])
            v31 = H.cast(v30, "float32")
            v32 = v31
            v33 = v27 + v32
            v34 = v33 * d0
            v36 = H.load_vector(z24[1, :64])
            v37 = H.cast(v36, "float32")
            v38 = v37
            v39 = H.load_vector(z29[1, :64])
            v40 = H.cast(v39, "float32")
            v41 = v40
            v42 = v38 + v41
            v43 = v42 * d0
            H.store_vector(out[i13, u * 64:u * 64 + 64], v12)
            H.store_vector(out[i22, u * 64:u * 64 + 64], v21)
            H.store_vector(out[i35, u * 64:u * 64 + 64], v34)
            H.store_vector(out[i44, u * 64:u * 64 + 64], v43)


# DERIVED gdn_pk nRb2u1tmctiles0scaled0tiles1 sha256 f4af3d4124875f9ec87adeaf7fa49665922b5fb8bf4455b396f9477fda2a62ba
@H.inline
def gdn_pk_w1(tid, nworkers, src, tiles, scaled, rows16, lamh, ctiles):
    for p in H.serial(tid, 64 // 2, nworkers):
        i1 = (p * 2)
        i4 = (p * 2 + 1)
        b8 = H.broadcast(lamh[p * 2], "float16", shape=(64,))
        b12 = H.broadcast(lamh[p * 2 + 1], "float16", shape=(64,))
        for u in H.serial(128 // 64):
            v2 = H.load_vector(src[i1, u * 64:u * 64 + 64])
            v5 = H.load_vector(src[i4, u * 64:u * 64 + 64])
            z7 = H.local_vector_array(shape=(2, 64), dtype="float16")
            z16 = H.local_vector_array(shape=(2, 64), dtype="float16")
            z21 = H.local_vector_array(shape=(2, 64), dtype="float16")
            v3 = H.cast(v2, "float16", numeric="qf32_convert")
            v6 = H.cast(v5, "float16", numeric="qf32_convert")
            H.zip_rows(z7[0:2, :], v3, v6)
            v9 = H.cast(b8, "float32")
            v10 = v2 * v9
            v11 = H.cast(v10, "float16", numeric="qf32_convert")
            v13 = H.cast(b12, "float32")
            v14 = v5 * v13
            v15 = H.cast(v14, "float16", numeric="qf32_convert")
            H.zip_rows(z16[0:2, :], v11, v15)
            v17 = H.cast(v2, "float16", numeric="qf32_convert")
            v18 = H.cast(v5, "float16", numeric="qf32_convert")
            v19 = H.cast(v2, "float16", numeric="qf32_convert")
            v20 = H.cast(v5, "float16", numeric="qf32_convert")
            H.zip_rows(z21[0:2, :], v19, v20)
            H.tile_store(tiles[p * 2:p * 2 + 2, u * 64:u * 64 + 64], z7[0:2, :])
            H.tile_store(scaled[p * 2:p * 2 + 2, u * 64:u * 64 + 64], z16[0:2, :])
            H.store_vector(rows16[i1, u * 64:u * 64 + 64], v17)
            H.store_vector(rows16[i4, u * 64:u * 64 + 64], v18)
            H.tile_store(ctiles[p * 2:p * 2 + 2, u * 64:u * 64 + 64], z21[0:2, :])


# DERIVED gdn_s6 nRb2u1tw sha256 081d6bea06a4dbec2574ddee0ceaf1d15e1e083424134568ed6b7a3c0965ae3c
@H.inline
def gdn_s6_w1(tid, nworkers, sr, lam, su, h):
    for p in H.serial(tid, 32 // 2, nworkers):
        i1 = (p * 2)
        i8 = (p * 2 + 1)
        b3 = H.broadcast(lam[63], "float32", shape=(64,))
        b10 = H.broadcast(lam[63], "float32", shape=(64,))
        for u in H.serial(128 // 64):
            v2 = H.load_vector(sr[i1, u * 64:u * 64 + 64])
            w5l = H.local_vector_array(shape=(4, 32), dtype="float32")
            w5 = w5l.reshape(2, 64)
            H.copy(dst=w5[0:2, 0:64], src=su[p * 2:p * 2 + 2, u * 64:u * 64 + 64], cast="float32", numeric="unzip_f16_f32")
            v6 = H.load_vector(w5[0, :64])
            v9 = H.load_vector(sr[i8, u * 64:u * 64 + 64])
            v12 = H.load_vector(w5[1, :64])
            v4 = v2 * b3
            v7 = v4 + v6
            v11 = v9 * b10
            v13 = v11 + v12
            v14 = H.cast(v7, "float16", numeric="qf32_convert")
            v15 = H.cast(v13, "float16", numeric="qf32_convert")
            H.store_vector(sr[i1, u * 64:u * 64 + 64], v7)
            H.store_vector(sr[i8, u * 64:u * 64 + 64], v13)
            H.store_vector(h[i1, u * 64:u * 64 + 64], v14)
            H.store_vector(h[i8, u * 64:u * 64 + 64], v15)


# DERIVED gdn_sp nRb1u1t sha256 2a51a9eebd1ca54a43edbf4620359ad8cfe0b6000641bbe65334e09c1eb4a720
@H.inline
def gdn_sp_w1(tid, nworkers, raw, sr, h):
    for p in H.serial(tid, 32 // 1, nworkers):
        i1 = (p * 1)
        for u in H.serial(128 // 64):
            v2 = H.load_vector(raw[i1, u * 64:u * 64 + 64])
            v3 = H.cast(v2, "float16", numeric="qf32_convert")
            H.store_vector(sr[i1, u * 64:u * 64 + 64], v2)
            H.store_vector(h[i1, u * 64:u * 64 + 64], v3)


# DERIVED tr_rt16 tr32ts sha256 40816623299b47ca55cbb34f58a657e5c6e7a87a3d582ac5570448c700d572f9
@H.inline
def tr_rt16_w1(tid, nworkers, src, dst, C, R):
    for c in H.serial(tid, R // 32, nworkers):
        H.convert_layout(src[c * 32:c * 32 + 32, :].transpose(1, 0), dst[:, c * 32:c * 32 + 32], network="word_shuffle")
