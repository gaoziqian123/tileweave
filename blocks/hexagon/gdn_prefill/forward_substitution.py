# 前向替代：i/j必须保持有序，不能当成独立并行迭代。
for i in H.serial(32):
    for j in H.serial(0, i):
        va = H.broadcast(A[i, j], "float32", shape=(128,))
        H.store_vector(W[i, :128], H.load_vector(W[i, :128]) - va * H.load_vector(W[j, :128]))
