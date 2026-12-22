@H.worker
def store_output(tid, nworkers, src, dst, tokens):
    # src is the logical [tokens * 4, dim] O_ROW32 tile plane (row = token * 4 +
    # head); dst is the [4, tokens, dim] FP32 row-major head slice of the
    # output. Each token plane is independent, so workers split the token axis.
    # unpack_pair_f16_f32 lowers each packed zip2 register to both FP32 rows at
    # once (the per-block core of the handwritten unpack_f16_f32 path).
    for t in H.serial(tid, tokens, nworkers):
        H.copy(dst=dst[0:4, t, :], src=src[t * 4:t * 4 + 4, :], cast="float32", numeric="unpack_pair_f16_f32")
