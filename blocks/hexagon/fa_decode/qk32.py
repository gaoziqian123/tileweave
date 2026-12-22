@H.inline
def qk32(q, keys, scale):
    # Vector表示逻辑元素，不表示一个物理寄存器。
    scores = H.vector(shape=(32,), dtype="float32", init=0)
    # q在32次row迭代中不变；循环外各加载一次，保持每行mpyacc先后顺序不变。
    q0 = H.load_vector(q[0:64])
    q1 = H.load_vector(q[64:128])
    for row in H.serial(0, 32, 4):
        # native_pair：这四个累加器只被整体初始化、mpyacc 累加和 x4 归约读取，
        # 声明后编译器跳过逻辑/原生双轨转换，原生 even/odd pair 始终为权威状态。
        acc0 = H.vector(shape=(64,), dtype="float32", init=0, layout="native_pair")
        acc1 = H.vector(shape=(64,), dtype="float32", init=0, layout="native_pair")
        acc2 = H.vector(shape=(64,), dtype="float32", init=0, layout="native_pair")
        acc3 = H.vector(shape=(64,), dtype="float32", init=0, layout="native_pair")
        # 与原d循环相同的累加顺序：先[0:64)，后[64:128)。
        acc0 = H.mpyacc(acc0, H.load_vector(keys[row + 0, 0:64]), q0, accumulate_dtype="float32")
        acc0 = H.mpyacc(acc0, H.load_vector(keys[row + 0, 64:128]), q1, accumulate_dtype="float32")
        acc1 = H.mpyacc(acc1, H.load_vector(keys[row + 1, 0:64]), q0, accumulate_dtype="float32")
        acc1 = H.mpyacc(acc1, H.load_vector(keys[row + 1, 64:128]), q1, accumulate_dtype="float32")
        acc2 = H.mpyacc(acc2, H.load_vector(keys[row + 2, 0:64]), q0, accumulate_dtype="float32")
        acc2 = H.mpyacc(acc2, H.load_vector(keys[row + 2, 64:128]), q1, accumulate_dtype="float32")
        acc3 = H.mpyacc(acc3, H.load_vector(keys[row + 3, 0:64]), q0, accumulate_dtype="float32")
        acc3 = H.mpyacc(acc3, H.load_vector(keys[row + 3, 64:128]), q1, accumulate_dtype="float32")
        # 四路归约：每对acc先low+high合成32 lane，再reduce_sum_f32x4得到4个归约和。
        four = H.reduce_sum_f32x4(acc0, acc1, acc2, acc3)
        scores = H.keep(scores, row, fill=four)
    return H.broadcast(scale, dtype="float32", shape=(32,)) * scores
