# 逻辑舍入边界；后端决定是否需要物理materialize指令/屏障。
old = H.round_to(aa * oq, "float32")
update = H.round_to(qkv * uu, "float32")
H.store_vector(o[:128], H.round_to(old + update, "float32"))
H.copy(dst=output[hv, t], src=o, cast="float16", numeric="qf32_convert")
