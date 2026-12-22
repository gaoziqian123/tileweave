neg = H.broadcast_bits(0xFBFF, "float16", shape=(1,))
if H.present(mask):
    mv = H.replace_bits(H.load_vector(cache.mask[tid, start:start + 64]), 0xFC00, 0xFBFF)
    scores = scores + mv
scores = H.keep(scores, valid, fill=neg)
