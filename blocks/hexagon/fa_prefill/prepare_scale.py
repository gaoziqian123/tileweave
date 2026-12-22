# self host boundary: FP32 scale * FP32 log2(e), then the FP16 HMX scale.
qk_scale = H.scalar_cast(H.scalar("float32", scale) * H.scalar("float32", 1.4426950408889634),
                         "float16", numeric="ieee_rne")
