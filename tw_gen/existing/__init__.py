"""Existing hand-written versions of blocks that have no library entry: the phase bodies of an operator kernel, copied as they are (only the buffer names became parameters).
Source: tilelang/examples/hexagon/gdn_prefill_v3/kernel_m6.py, p3 (read only).  They compute 64 rows (one chunk) on one thread."""
GDN_P3_SOURCE = "tilelang/examples/hexagon/gdn_prefill_v3/kernel_m6.py:186-206 (p3)"

GDN_GATE = '''
@H.inline
def gdn_gate_existing(v, ks, beta, vp):
    beta_vector = H.load_vector(beta[:64])
    for p in H.serial(32):
        vil = H.local_vector_array(shape=(8, 32), dtype="float32")
        vi = vil.reshape(2, 128)
        H.copy(dst=vi[0:2, :], src=ks[2 * p:2 * p + 2, :], cast="float32", numeric="widen_pair_qf32")
        x0 = H.qf32_mul(H.load_vector(v[2 * p, :128]) - H.qf32_round(H.load_vector(vi[0, :128])), beta_vector[2 * p])
        x1 = H.qf32_mul(H.load_vector(v[2 * p + 1, :128]) - H.qf32_round(H.load_vector(vi[1, :128])), beta_vector[2 * p + 1])
        H.zip_store(vp[2 * p:2 * p + 2, :128], x0, x1, numeric="qf32_state")


@H.worker
def gdn_gate(tid, nworkers, v, ks, beta, vp, rows):
    H.stack_budget(16384)
    if tid == 0:
        gdn_gate_existing(v, ks, beta, vp)
'''

GDN_DECAY = '''
@H.inline
def gdn_decay_existing(qk, decay, a):
    for p in H.serial(32):
        qz = H.local_vector_array(shape=(2, 64), dtype="float16")
        dz = H.local_vector_array(shape=(2, 64), dtype="float16")
        az = H.local_vector_array(shape=(2, 64), dtype="float16")
        H.tile_load(qz[0:2, :], qk[2 * p:2 * p + 2, 0:64])
        H.zip_rows(dz[0:2, :], decay[2 * p, :64], decay[2 * p + 1, :64])
        H.store_vector(az[0, :64], H.load_vector(qz[0, :64]) * H.load_vector(dz[0, :64]))
        H.store_vector(az[1, :64], H.load_vector(qz[1, :64]) * H.load_vector(dz[1, :64]))
        H.tile_store(a[2 * p:2 * p + 2, 0:64], az[0:2, :])


@H.worker
def gdn_decay(tid, nworkers, qk, decay, a, rows):
    H.stack_budget(16384)
    if tid == 0:
        gdn_decay_existing(qk, decay, a)
'''

# the whole phase as in the kernel (both halves in one loop over row pairs)
GDN_P3 = '''
@H.inline
def gdn_p3_existing(v, ks, beta, vp, qk, decay, a):
    beta_vector = H.load_vector(beta[:64])
    for p in H.serial(32):
        vil = H.local_vector_array(shape=(8, 32), dtype="float32")
        vi = vil.reshape(2, 128)
        H.copy(dst=vi[0:2, :], src=ks[2 * p:2 * p + 2, :], cast="float32", numeric="widen_pair_qf32")
        x0 = H.qf32_mul(H.load_vector(v[2 * p, :128]) - H.qf32_round(H.load_vector(vi[0, :128])), beta_vector[2 * p])
        x1 = H.qf32_mul(H.load_vector(v[2 * p + 1, :128]) - H.qf32_round(H.load_vector(vi[1, :128])), beta_vector[2 * p + 1])
        H.zip_store(vp[2 * p:2 * p + 2, :128], x0, x1, numeric="qf32_state")
        qz = H.local_vector_array(shape=(2, 64), dtype="float16")
        dz = H.local_vector_array(shape=(2, 64), dtype="float16")
        az = H.local_vector_array(shape=(2, 64), dtype="float16")
        H.tile_load(qz[0:2, :], qk[2 * p:2 * p + 2, 0:64])
        H.zip_rows(dz[0:2, :], decay[2 * p, :64], decay[2 * p + 1, :64])
        H.store_vector(az[0, :64], H.load_vector(qz[0, :64]) * H.load_vector(dz[0, :64]))
        H.store_vector(az[1, :64], H.load_vector(qz[1, :64]) * H.load_vector(dz[1, :64]))
        H.tile_store(a[2 * p:2 * p + 2, 0:64], az[0:2, :])
'''
EXISTING = {"gdn_gate": GDN_GATE, "gdn_decay": GDN_DECAY}
