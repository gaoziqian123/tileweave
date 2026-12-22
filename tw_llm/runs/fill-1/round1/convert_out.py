@H.worker
def store_output(tid, nworkers, src, dst, tokens, gqa):
    tokens = H.scalar_cast(tokens, "int32")
    for t in H.serial(tid, tokens, nworkers):
        for i in H.serial(gqa // 2):
            H.copy(
                dst=dst[i * 2:i * 2 + 2, t, 0:128],
                src=src[(t * (gqa // 2) + i) * 2:(t * (gqa // 2) + i) * 2 + 2, 0:128],
                cast="float32",
                numeric="unpack_pair_f16_f32",
            )
