@H.worker
def store_output(tid, nworkers, src, dst, tokens, gqa):
    # src: logical [tokens * gqa, dim] O_ROW32 plane (row = token * gqa + head);
    # dst: [gqa, tokens, dim] FP32 (DDR output slice or VTCM staging slot).
    for t in H.serial(tid, tokens, nworkers):
        H.copy(dst=dst[0:gqa, t, :], src=src[t * gqa:t * gqa + gqa, :], cast="float32", numeric="unpack_pair_f16_f32")
